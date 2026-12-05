"""Bogoliubov quantum depletion of a uniform gas with the s-d pseudopotential.

From the depletion note (Nov 2026). Interaction V(k) = g0 - 2 g2 k^2 P2(cos th),
with g0 = 4 pi hbar^2 a0 / m and g2 = 2 sqrt(5) pi hbar^2 a02 / m (this g2 is
1/3 of cfg.g2/Np: the code writes the same kernel as (k^2/3 - k_z^2)).

    beta  = 8 m n g2 / hbar^2 = 16 sqrt(5) pi n a02          (= 2 chi / 3)
    v_k^2 = (eps x/2 - n g0)^2 / (2 sqrt(B) (A + sqrt(B)))   x = beta P2 for k < Lam
    A     = eps (1 - x/2) + n g0,   B = eps (eps (1 - x) + 2 n g0)

The closed form above equals the note's Eq. (5), (A/sqrt(B) - 1)/2, since
A^2 - B = (eps x/2 - n g0)^2; it has no cancellation at large k.

Lam is the largest k at which the k^2 form holds (~1/r0, the range of the
anisotropic interaction); above it only g0 acts. The physical depletion uses
Lam = 1/r0 with r0 ~ 1-10 nm, NOT the simulation's cutoff: the GPE contains no
quantum depletion at all, so this is a separate, analytic check that the GPE's
premise (almost every atom condensed) holds.

beta > 1 makes modes near k || z dynamically unstable (B < 0): their v_k^2
is undefined. Those modes are left out and reported in `unstable`.

Pure numpy: imports on any machine.
"""
from __future__ import annotations

import math

import numpy as np

HBAR = 1.054571817e-34


def beta(n, a02):
    """beta = 16 sqrt(5) pi n a02 (n in m^-3, a02 in m^3). Unstable above 1."""
    return 16 * math.sqrt(5) * math.pi * n * a02


def depletion(n, a0, a02, m, Lam, *, nodes=48, decades=8):
    """Depleted fraction n_ex/n of a uniform gas at density n (m^-3).

    Returns dict(beta, nex_over_n, swave, unstable): `swave` is the depletion
    with a02 = 0, (8/3 sqrt(pi)) sqrt(n a0^3); `unstable` is True if some mode
    below Lam has an imaginary frequency (beta > 1); those are excluded.
    """
    ng0 = n * 4 * math.pi * HBAR**2 * a0 / m
    b = beta(n, a02)
    k0 = math.sqrt(2 * m * ng0) / HBAR                  # 1 / healing length
    mu, wmu = np.polynomial.legendre.leggauss(nodes)
    mu, wmu = 0.5 * (mu + 1), 0.5 * wmu                 # mu = cos(theta) in [0, 1]
    P2 = 0.5 * (3 * mu**2 - 1)

    def segment(k_lo, k_hi, x_of_P2):
        """integral of k^3 v^2 / (2 pi^2) d(ln k) dmu over [k_lo, k_hi]."""
        n_sub = max(1, int(math.ceil(math.log10(k_hi / k_lo) * 4)))
        edges = np.geomspace(k_lo, k_hi, n_sub + 1)
        t, wt = np.polynomial.legendre.leggauss(nodes)
        total, unstable = 0.0, False
        for a, c in zip(edges[:-1], edges[1:]):
            la, lc = math.log(a), math.log(c)
            lk = 0.5 * (lc - la) * t + 0.5 * (lc + la)
            wl = 0.5 * (lc - la) * wt
            k = np.exp(lk)[:, None]
            eps = HBAR**2 * k**2 / (2 * m)
            x = x_of_P2[None, :]
            B = eps * (eps * (1 - x) + 2 * ng0)
            ok = B > 0
            unstable |= bool((~ok).any())
            sB = np.sqrt(np.where(ok, B, 1.0))
            A = eps * (1 - x / 2) + ng0
            v2 = np.where(ok, (eps * x / 2 - ng0)**2 / (2 * sB * (A + sB)), 0.0)
            total += float(((k**3 * v2) @ wmu) @ wl) / (2 * math.pi**2)
        return total, unstable

    k_lo = 1e-4 * min(k0, Lam)
    I1, unstable = segment(k_lo, Lam, b * P2)
    I2, _ = segment(Lam, Lam * 10**decades + k0 * 10**decades, 0 * P2)
    swave = 8 / (3 * math.sqrt(math.pi)) * math.sqrt(n * a0**3)
    return dict(beta=b, nex_over_n=(I1 + I2) / n, swave=swave, unstable=unstable)


def max_a02(n, a0, m, Lam, target, *, tol=1e-3):
    """Largest a02 with n_ex/n <= target at density n (bisection in log a02).
    None if even a02 -> 0 exceeds the target (the s-wave part alone does)."""
    if depletion(n, a0, 0.0, m, Lam)["nex_over_n"] > target:
        return None
    lo, hi = 1e-30, 0.999 / (16 * math.sqrt(5) * math.pi * n)      # beta < 1
    if depletion(n, a0, hi, m, Lam)["nex_over_n"] <= target:
        return hi
    while hi / lo > 1 + tol:
        mid = math.sqrt(lo * hi)
        if depletion(n, a0, mid, m, Lam)["nex_over_n"] <= target:
            lo = mid
        else:
            hi = mid
    return lo
