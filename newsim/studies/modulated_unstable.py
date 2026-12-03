"""a02 = 1e-22 (about twice the instability threshold) with the trap modulated.

The ground state has g2 off (a02_initial = 0: with g2 this strong there is no
ground state to find); g2 is quenched on at t = 0 and the drive starts at t = 0.

Drives (whole trap strength, V -> V (1 + A sin(w t))^2, A = 0.1):
    breathing_sqrt5     w = sqrt(5) omega   (89 Hz)  breathing (monopole) resonance
    parametric_2sqrt5   w = 2 sqrt(5) omega (179 Hz) parametric resonance of the same mode
    undriven            no modulation: the instability on its own

The cutoff is lowered to 5e6 m^-1, just above the band edge at the cloud
centre (k_on ~ 4.1e6), so the instability grows slowly enough (onset ~10 ms
predicted) for the drive to act for about one breathing period (11.2 ms)
before it takes over. With the earlier 1e7 the onset is ~1 ms.

Every run is paired with an a02 = 0 control from the same ground state.

    python -m newsim.studies.modulated_unstable --dry-run
"""
from __future__ import annotations

import math
from dataclasses import replace

from ..config import SimulationConfig
from .common import cli, describe_instability, run_study, tf_peak_density, timing

NAME = "modulated_unstable"
OMEGA = 2 * math.pi * 40
DTAU = 3e-4                    # real-time step, units of 1/omega (1.19 us)
T_RUN = 25e-3                  # s
MOD_AMP = 0.1

BASE = SimulationConfig(
    Np=1e5, m=1.9e-25, omega=OMEGA, a0=2e-9,
    a02=1e-22, a02_initial=0.0, g2_ramp="quench", g2_ramp_start=0.0,
    up=12e-6, N=192, sigma=7e-6,
    gamma=1.0, imag_gamma=1.0,
    **timing(T_RUN, DTAU, OMEGA),
    imag_dtau=5e-4, imag_max_steps=40_000, tolerance=1e-11,
    cutoff="Hard Cutoff", cutoff_kc=5e6,
    include_g0=True, include_g2=True, high_precision=True,
    track_waist=True, track_modes=True,
)

RUNS = {
    "undriven":          BASE,
    "breathing_sqrt5":   replace(BASE, modulation_amp=MOD_AMP,
                                 modulation_freq=math.sqrt(5)),
    "parametric_2sqrt5": replace(BASE, modulation_amp=MOD_AMP,
                                 modulation_freq=2 * math.sqrt(5)),
}

DESCRIPTIONS = {
    "undriven":          "a02 = 1e-22 quenched at t=0, static harmonic trap",
    "breathing_sqrt5":   "a02 = 1e-22 quenched at t=0, trap modulated at sqrt(5) omega, A=0.1",
    "parametric_2sqrt5": "a02 = 1e-22 quenched at t=0, trap modulated at 2 sqrt(5) omega, A=0.1",
}


def preflight(cfg):
    print("\npredictions (Thomas-Fermi estimate, before any ground state)")
    print(describe_instability(cfg, tf_peak_density(cfg), "TF centre"))
    print(f"  breathing mode sqrt(5) omega = {math.sqrt(5)*cfg.omega/2/math.pi:.1f} Hz, "
          f"period {2*math.pi/(math.sqrt(5)*cfg.omega)*1e3:.2f} ms")
    print(f"  cloud TF radius {cfg.tf_radius*1e6:.2f} um, box half-width {cfg.up*1e6:.1f} um")


def main(out=None, device=None, only=None, dry_run=False, smoke=False):
    return run_study(NAME, RUNS, out=out, device=device, only=only, dry_run=dry_run,
                     smoke=smoke, descriptions=DESCRIPTIONS, preflight=preflight)


if __name__ == "__main__":
    cli(main, __doc__)
