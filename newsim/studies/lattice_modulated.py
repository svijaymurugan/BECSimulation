"""Amplitude-modulated optical lattice, periodic cell, physically valid depletion.

Goal: an instability with beta < 1 and quantum depletion n_ex/n < 0.01 for an
interaction range r0 = 10 nm (Lam = 1/r0), g0 fixed. In that regime g2 alone
cannot make the gas unstable (that needs beta > 1), so the instability comes
from the drive and g2 only shifts it. The shift is the signal.

    V(t) = s (1 + A sin(w t)) E_R sin^2(pi x_i / d)

Mechanism (parametric resonance): modulating the depth modulates the
density of every lattice plane, which pumps Bogoliubov pairs at half the
drive frequency. The drive frequency is scanned around W0 = 2 w_B(G/2), G = 2 pi/d
(free dispersion; the lattice's band structure shifts the real resonances).

Measured at N = 64 on a CPU before this study was run (lattice along z, 30 ms):
unstable for w = 0.8 - 1.1 W0, not at 0.7 W0; by 30 ms 6 - 80 % of the atoms
had left k = 0 and the lattice harmonics. The pumped modes are mostly IN the
lattice planes (the planes break up along x), not along the lattice axis.

The g2 fingerprint: w_B(k)^2 = eps (eps (1 - beta P2) + 2 n g0). With the
lattice along z the in-plane modes have k perpendicular to z (P2 = -1/2):
g2 raises their frequency. With the lattice along x the planes contain z, and
g2 lowers the frequency of in-plane modes along z (P2 = +1) and raises it for
those along y - so g2 can also pick the ORIENTATION of the pattern. Compare
each g2 run with its control: onset time, and the non-condensate fraction
(1 - kspace_fractions[:, "k0+lattice"]) recorded every measurement.

Caveat: the 8.4 um cell has discrete modes (spacing 2 pi / 8.4 um), so a
small g2 shift can move a mode in or out of resonance; onset differences near
the edges of the unstable range are exaggerated relative to an infinite gas.

Each run starts from its own ground state (g2 on in the g2 run, off in the
control; beta < 1, so the g2 ground state exists), so nothing is quenched, and
both get the same small seed noise (seed_amp), standing in for the quantum
fluctuations an instability grows from; without it the growth starts from
round-off, ~35 e-folds instead of ~12.

    python -m newsim.studies.lattice_modulated --dry-run
"""
from __future__ import annotations

import math
from dataclasses import replace

from .. import depletion as dep
from ..config import SimulationConfig
from .common import (cli, density_si, describe_depletion, describe_instability,
                     mean_density, run_study, timing)

NAME = "lattice_modulated"
OMEGA = 2 * math.pi * 40
CELL = 8.4e-6                  # periodic cell side, m
D = 0.84e-6                    # lattice spacing: 10 sites; G/2 = pi/d ~ 1.3 / healing length
DTAU = 5e-4                    # 2 us; >100 steps per drive period at w ~ 50 omega
T_RUN = 30e-3                  # s
R0 = 10e-9                     # range of the anisotropic interaction (Lam = 1/r0)
A02 = 1.5e-24                  # m^3 = (11.4 nm)^3: n_ex/n < 0.01 at r0 = 10 nm everywhere seen -
                               # mean 2.8e-3, deepest lattice 4.1e-3, densest spot after the
                               # instability (5x the mean, N = 64 test) 8.8e-3
DEPTH, MOD = 2.0, 0.8          # s = 2 E_R, driven between 0.4 and 3.6 E_R

BASE = SimulationConfig(
    Np=1e5, m=1.9e-25, omega=OMEGA, a0=2e-9,
    a02=A02,                                  # g2 on from t = 0, in the ground state too
    up=CELL / 2, N=128, sigma=10e-6,
    trap_kind="lattice", lattice_axes="z", lattice_spacing=D, lattice_depth=DEPTH,
    lattice_mod_amp=MOD, lattice_mod_freq=1.0,              # set per run below
    seed_amp=1e-4, seed_rng=1,
    **timing(T_RUN, DTAU, OMEGA),
    imag_dtau=5e-4, imag_max_steps=40_000, tolerance=1e-11,
    cutoff="Hard Cutoff", cutoff_kc=1.5e7,
    include_g0=True, include_g2=True, high_precision=True,
    track_waist=True, track_modes=True,
)


def bogoliubov(cfg, k_l, P2, rho):
    """w_B (units of omega) of a uniform gas at unitless density rho, for a mode
    with |k| = k_l (units 1/l) at P2 = P2(cos theta) to z. Free dispersion: the
    lattice's own band structure shifts this, which is why the runs scan w."""
    eps = 0.5 * k_l**2
    mu = rho * cfg.G0
    b = dep.beta(density_si(cfg, rho), cfg.a02)
    return math.sqrt(eps * (eps * (1 - b * P2) + 2 * mu))


def w_res(cfg):
    """2 w_B(G/2) with no g2: the degenerate parametric resonance."""
    rho = mean_density(cfg)
    return 2 * bogoliubov(replace(cfg, a02=0.0), math.pi * cfg.l / cfg.lattice_spacing, 1.0, rho)


W0 = w_res(BASE)
SCAN = (0.8, 0.9, 1.0, 1.1, 1.2)


def run(axes, f):
    return replace(BASE, lattice_axes=axes, lattice_mod_freq=f * W0)


RUNS = {f"z_w{f:.1f}": run("z", f) for f in SCAN}
RUNS.update({f"x_w{f:.1f}": run("x", f) for f in SCAN})

DESCRIPTIONS = {k: (f"periodic cell, a02 = {c.a02:.2g} (beta < 1), lattice along "
                    f"{c.lattice_axes}, d = {c.lattice_spacing*1e6:g} um, s = {c.lattice_depth:g} E_R "
                    f"x (1 + {c.lattice_mod_amp:g} sin(w t)), w = {c.lattice_mod_freq:.2f} omega")
                for k, c in RUNS.items()}


def preflight(cfg):
    rho = mean_density(cfg)
    l, d = cfg.l, cfg.lattice_spacing
    E_R = 0.5 * (math.pi * l / d)**2
    print("\npredictions (uniform gas at the mean density; the lattice raises the "
          "density at the sites, checked again at the ground state)")
    print(describe_instability(cfg, rho, "mean density"))
    print(describe_depletion(cfg, rho, "at the mean density"))
    print(describe_depletion(cfg, 2 * rho, "at 2x the mean density"))
    kG2 = math.pi * l / d
    print(f"  lattice: d = {d*1e6:g} um, E_R = {E_R:.2f} hbar w, mu = {rho*cfg.G0:.2f} hbar w, "
          f"G/2 = pi/d = {kG2:.2f}/l, healing length 1/sqrt(2 mu) = {1/math.sqrt(2*rho*cfg.G0):.3f} l")
    w0 = W0
    wz = 2 * bogoliubov(cfg, kG2, 1.0, rho)
    wx = 2 * bogoliubov(cfg, kG2, -0.5, rho)
    print(f"  degenerate resonance 2 w_B(G/2): control {w0:.3f} omega ({w0*cfg.omega/2/math.pi:.0f} Hz); "
          f"with g2, lattice along z {wz:.3f} ({(wz-w0)/w0:+.2%}), along x {wx:.3f} ({(wx-w0)/w0:+.2%})")
    print(f"  scan: w = {', '.join(f'{f:g}' for f in SCAN)} x {w0:.2f} omega, lattice along z and x")


def main(out=None, device=None, only=None, dry_run=False, smoke=False):
    return run_study(NAME, RUNS, out=out, device=device, only=only, dry_run=dry_run,
                     smoke=smoke, periodic=True, descriptions=DESCRIPTIONS,
                     preflight=preflight, separate_ground_states=True)


if __name__ == "__main__":
    cli(main, __doc__)
