"""a02 itself modulated in time, in a uniform periodic cell: an instability CAUSED
by g2 while beta < 1 and the depletion stays valid.

    a02(t) = a02 (1 + A sin(W t)),   nothing else driven, no trap

A static g2 with beta < 1 cannot make the gas unstable: every Bogoliubov
frequency, w_B^2 = eps (eps (1 - beta P2) + 2 mu), is real. Modulating g2
makes w_B^2 oscillate,

    w_B(t)^2 = w_B^2 - eps^2 (A beta) P2 sin(W t),

which is exactly a Mathieu equation for the density fluctuation of each mode
(only the interaction is modulated, so there is no damping-like term). Pairs
of modes with 2 w_B(k) = W grow at

    Gamma = eps^2 A beta |P2| / (4 w_B)                 (units of omega)

- proportional to the g2 MODULATION (A beta): no g2, no growth. The a02 = 0
  control has no drive at all, so it must stay flat; the static-g2 run
  (A = 0, same beta) must stay flat too. Those two are the null results.
- largest for k along z (P2 = 1), half as large for k perpendicular to z
  (P2 = -1/2), zero at the magic angle. The pattern should be stripes
  perpendicular to z, with wavelength 2 pi / k_res: the g2 fingerprint.
- the gas is uniform, so before the instability saturates the density is
  the mean density everywhere and the depletion check is exact.

Depletion (r0 = 10 nm, the note's Eq. 5) is evaluated at the PEAK of the
drive, a02 (1 + A): A02 is chosen so that is < 0.0075 at the mean density.

Resonances: W = 2 w_B for the cell mode k = n * 2 pi / L along z, with the
time-averaged g2 included. Gamma grows like eps ~ k^2, so the pumped modes
are short (0.4 - 0.6 um) to grow ~12 e-folds in the run; they are well inside
the cutoff and resolved on the grid (k_max = 3.5 k_res at n = 22). The
growth is set by the resonance, not by the cutoff, unlike beta > 1.

Runs:  z14, z18, z22   W tuned to n = 14, 18, 22 along z (rate ~ k^2)
       z18_A0.5        half the drive: rate halves if it is the g2 drive
       static          A = 0: static g2, beta < 1 -> nothing grows

    python -m newsim.studies.g2_modulated --dry-run
"""
from __future__ import annotations

import math
from dataclasses import replace

from .. import depletion as dep
from ..config import SimulationConfig
from .common import cli, density_si, describe_depletion, mean_density, run_study, timing

NAME = "g2_modulated"
OMEGA = 2 * math.pi * 40
CELL = 8.4e-6                  # periodic cell side, m (mean density 1.69e14 cm^-3)
DTAU = 2e-4                    # >= 50 steps per drive period at W ~ 600 omega
T_RUN = 40e-3                  # s
A02 = 1.75e-24                 # m^3, time-averaged; peak a02 (1 + A) = 3.5e-24
AMP = 1.0                      # a02 swings between 0 and 2 A02

BASE = SimulationConfig(
    Np=1e5, m=1.9e-25, omega=OMEGA, a0=2e-9,
    a02=A02,                                  # g2 on in the ground state too (static part)
    up=CELL / 2, N=128, sigma=10e-6, trap_kind="none",
    g2_mod_amp=AMP, g2_mod_freq=1.0,          # set per run below
    seed_amp=1e-4, seed_rng=1,
    **timing(T_RUN, DTAU, OMEGA),
    imag_dtau=5e-4, imag_max_steps=40_000, tolerance=1e-11,
    cutoff="Hard Cutoff", cutoff_kc=2.5e7,    # above every resonance (k_res <= 1.65e7)
    include_g0=True, include_g2=True, high_precision=True,
    track_waist=True, track_modes=True,
)


def dk(cfg):
    """Mode spacing of the periodic cell, units of 1/l."""
    return 2 * math.pi * cfg.l / (2 * cfg.up)


def mode(cfg, n, P2, amp=None):
    """(eps, w_B, Gamma) in units of omega for |k| = n dk at P2, time-averaged g2."""
    rho = mean_density(cfg)
    b = dep.beta(density_si(cfg, rho), cfg.a02)
    eps = 0.5 * (n * dk(cfg))**2
    wB = math.sqrt(eps * (eps * (1 - b * P2) + 2 * rho * cfg.G0))
    A = cfg.g2_mod_amp if amp is None else amp
    return eps, wB, eps**2 * A * b * abs(P2) / (4 * wB)


def run(n, amp=AMP):
    return replace(BASE, g2_mod_amp=amp, g2_mod_freq=2 * mode(BASE, n, 1.0)[1])


RUNS = {
    "z14": run(14),
    "z18": run(18),
    "z22": run(22),
    "z18_A0.5": run(18, 0.5),
    "static": replace(BASE, g2_mod_amp=0.0, g2_mod_freq=0.0),
}


def _describe(c):
    if not c.g2_mod_amp:
        return f"uniform periodic cell, static a02 = {c.a02:.3g} (beta < 1), no drive"
    return (f"uniform periodic cell, a02(t) = {c.a02:.3g} (1 + {c.g2_mod_amp:g} sin(W t)), "
            f"W = {c.g2_mod_freq:.2f} omega")


DESCRIPTIONS = {k: _describe(c) for k, c in RUNS.items()}


def preflight(cfg):
    rho = mean_density(cfg)
    T = cfg.ev_time / cfg.tau
    print("\npredictions (uniform gas at the mean density; exact until it saturates)")
    print(f"  mu = {rho*cfg.G0:.2f} hbar w, cell mode spacing dk = {dk(cfg):.4f}/l "
          f"= {dk(cfg)/cfg.l:.3g} m^-1, run = {T:.1f} / omega")
    print(describe_depletion(cfg, rho, "time-averaged a02"))
    print(describe_depletion(replace(cfg, a02=cfg.a02 * (1 + AMP)), rho,
                             f"peak a02 = {cfg.a02*(1+AMP):.3g}"))
    for label, c in RUNS.items():
        if not c.g2_mod_amp:
            print(f"  {label:9s} no drive: all w_B real (beta < 1) -> nothing grows")
            continue
        n = min(range(1, 60), key=lambda m: abs(2 * mode(c, m, 1.0)[1] - c.g2_mod_freq))
        eps, wB, G = mode(c, n, 1.0)
        Gx = mode(c, n, -0.5)[2]
        k = n * dk(c) / c.l
        print(f"  {label:9s} W = {c.g2_mod_freq:7.2f} omega ({c.g2_mod_freq*c.omega/2/math.pi:6.0f} Hz) "
              f"-> k = {n} dk = {k:.3g} m^-1 (period {2*math.pi/k*1e6:.2f} um, eps = {eps:.0f})")
        print(f"            Gamma along z {G:.2f} omega (e-fold {1e3/(G*c.omega):.2f} ms, "
              f"{G*T:.0f} e-folds in the run); perpendicular to z {Gx:.2f} omega")


def main(out=None, device=None, only=None, dry_run=False, smoke=False):
    return run_study(NAME, RUNS, out=out, device=device, only=only, dry_run=dry_run,
                     smoke=smoke, periodic=True, descriptions=DESCRIPTIONS,
                     preflight=preflight, separate_ground_states=True)


if __name__ == "__main__":
    cli(main, __doc__)
