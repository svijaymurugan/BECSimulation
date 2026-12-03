"""A static 1-D optical lattice in a periodic cell (no harmonic trap), a02 = 1e-22.

    V = s E_R sin^2(pi x_i / d),   E_R = (hbar pi / d)^2 / 2m

The cell is 2*up = 8.4 um on a side, so the mean density (~5.5e-3) is close to
the trapped cloud's centre (6.2e-3) and chi = 4 rho G2 is comparable to the
harmonic studies. Ground state: ITE in the lattice with g0 only; g2 is
quenched on at t = 0.

The lattice imprints a density modulation at k = 2 pi/d. The g2 unstable band
runs along z from k_on ~ 4.4e6 to the cutoff k_c = 1e7 m^-1, so the spacing
decides whether the lattice SEEDS the instability:

    uniform       no lattice: the instability grows from round-off only
    z_d1.05_s5    baseline: lattice along z, 2 pi/d = 6.0e6, inside the band
    x_d1.05_s5    same lattice along x, where the g2 kernel is stabilising
    z_d1.05_s1    shallow lattice (V0 ~ mu)
    z_d1.05_s15   deep lattice: separated pancakes
    z_d0.525_s5   d = 0.525 um (~ a 1064 nm retro-reflected lattice): 2 pi/d = 1.2e7,
                  above the cutoff, so g2 is blind to it
    z_d2.8_s5     d = 2.8 um: 2 pi/d = 2.2e6, below the band edge

Every run is paired with an a02 = 0 control from the same ground state.

Other lattice knobs (Morsch & Oberthaler, RMP 78, 179 (2006); Bloch, Dalibard &
Zwerger, RMP 80, 885 (2008)) - depth ramps, amplitude modulation, moving or
shaken lattices, tilts, superlattices - are time-dependent follow-ups.

    python -m newsim.studies.lattice_periodic --dry-run
"""
from __future__ import annotations

import math
from dataclasses import replace

from ..config import SimulationConfig
from .common import cli, describe_instability, mean_density, run_study, timing

NAME = "lattice_periodic"
OMEGA = 2 * math.pi * 40
DTAU = 1e-4                    # 0.40 us
T_RUN = 5e-3                   # s
CELL = 8.4e-6                  # periodic cell side, m: 8 sites of 1.05, 16 of 0.525, 3 of 2.8

BASE = SimulationConfig(
    Np=1e5, m=1.9e-25, omega=OMEGA, a0=2e-9,
    a02=1e-22, a02_initial=0.0, g2_ramp="quench", g2_ramp_start=0.0,
    up=CELL / 2, N=128, sigma=10e-6,          # sigma: ITE starting guess only
    trap_kind="lattice", lattice_axes="z", lattice_spacing=1.05e-6, lattice_depth=5.0,
    **timing(T_RUN, DTAU, OMEGA),
    imag_dtau=5e-4, imag_max_steps=40_000, tolerance=1e-11,
    cutoff="Hard Cutoff", cutoff_kc=1e7,
    include_g0=True, include_g2=True, high_precision=True,
    track_waist=True, track_modes=True,
)


def lattice(axes, d_um, s):
    return replace(BASE, lattice_axes=axes, lattice_spacing=d_um * 1e-6, lattice_depth=s)


RUNS = {
    "uniform":     replace(BASE, trap_kind="none"),
    "z_d1.05_s5":  lattice("z", 1.05, 5.0),
    "x_d1.05_s5":  lattice("x", 1.05, 5.0),
    "z_d1.05_s1":  lattice("z", 1.05, 1.0),
    "z_d1.05_s15": lattice("z", 1.05, 15.0),
    "z_d0.525_s5": lattice("z", 0.525, 5.0),
    "z_d2.8_s5":   lattice("z", 2.8, 5.0),
}

DESCRIPTIONS = {k: (f"periodic cell, a02 = 1e-22 quenched at t=0, "
                    + ("no lattice" if c.trap_kind == "none" else
                       f"lattice along {c.lattice_axes}, d = {c.lattice_spacing*1e6:g} um, "
                       f"s = {c.lattice_depth:g} E_R"))
                for k, c in RUNS.items()}


def preflight(cfg):
    print("\npredictions (uniform gas at the mean density)")
    print(describe_instability(cfg, mean_density(cfg), "mean density"))
    print("  lattice wavevectors 2 pi/d and recoil energies:")
    for label, c in RUNS.items():
        if c.trap_kind != "lattice":
            continue
        E_R = 0.5 * (math.pi * c.l / c.lattice_spacing)**2
        print(f"    {label:14s} 2pi/d = {2*math.pi/c.lattice_spacing:.2e} m^-1, "
              f"E_R = {E_R:6.2f} hbar w, V0 = {c.lattice_depth*E_R:7.1f} hbar w")


def main(out=None, device=None, only=None, dry_run=False, smoke=False):
    return run_study(NAME, RUNS, out=out, device=device, only=only, dry_run=dry_run,
                     smoke=smoke, periodic=True, descriptions=DESCRIPTIONS,
                     preflight=preflight)


if __name__ == "__main__":
    cli(main, __doc__)
