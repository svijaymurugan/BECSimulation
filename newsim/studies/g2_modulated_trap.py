"""a02 modulated in time, in an elongated (cigar) harmonic trap.

    a02(t) = a02 (1 + A sin(W t)),   static trap, nothing else driven

Why a cigar. The pumped waves are short (0.38 um), so they are fast
(v_g ~ 9 mm/s) and leave the pumped region - the cloud - before they grow.
Measured at N = 96 in the round trap (R = 6.8 um, z18 drive): no growth at
the valid a02; with a02 x3 and x10 the growth rate was ~ Gamma_local - v_g/R,
i.e. the trap adds a loss v_g/R (4.4 omega_40 there) to the uniform-gas rate
Gamma = eps^2 A beta |P2| / (4 w_B). At our beta, Gamma ~ 2-3 omega_40, so the
cloud must be long ALONG z (the direction the waves run) for the loss to be
small: here R_z = 50 um, loss ~ 0.7 omega_40.

Trap: radial 100 Hz (so the cloud is thin and the grid stays affordable), axial
set by R_z; the atom number is chosen so the centre density equals the
trapped/periodic runs' (1.89e14 cm^-3): same beta, same depletion. The unit of
time and energy here is the RADIAL frequency, omega = 2 pi 100 Hz.

W is tuned to the resonance 2 w_B(k) = W of k along z at the centre density,
for the z22 wavelength (0.38 um). Expected: stripes perpendicular to z,
growing fastest in the middle of the cigar. Waves with any radial component
leave the thin cloud almost at once, so the orientation should be even
cleaner than in the periodic cell.

Measured every sample (cfg.kspace_band): the share of atoms with |k| in a shell
around the resonance ("band"), along z ("band_z") and across z ("band_perp").

Absorbing layers. The box is periodic, so without them waves leaving one end
of the cigar would cross the empty gap in ~1 ms and re-enter at the other:
a ring, not a trap. In a real trap these atoms (eps ~ 120 hbar omega) run far
out and do not return for ~half an axial period (~90 ms). So a layer at every
face (1 um radially, 5 um along z) removes them; `norms` in run.npz records
the norm, and its loss is the number of atoms pumped out of the cloud.

    python -m newsim.studies.g2_modulated_trap --dry-run
"""
from __future__ import annotations

import math
from dataclasses import replace

from .. import depletion as dep
from ..config import HBAR, SimulationConfig
from .common import cli, density_si, describe_depletion, run_study, tf_peak_density, timing
from .g2_modulated import A02, AMP, CELL

NAME = "g2_modulated_trap"
M, A0 = 1.9e-25, 2e-9
OMEGA = 2 * math.pi * 100          # radial trap frequency: the unit of time here
N0 = 1.891e20                      # centre density, m^-3 (the 40 Hz round trap's)
R_Z = 50e-6                        # axial TF half-length, m
DT = 0.796e-6                      # s, the same physical step as the other g2 studies
DTAU = DT * OMEGA
T_RUN = 60e-3
K22 = 22 * 2 * math.pi / CELL      # the periodic cell's z22 wavelength, 0.38 um

MU = N0 * 4 * math.pi * HBAR**2 * A0 / M          # TF chemical potential, J
R_PERP = math.sqrt(2 * MU / M) / OMEGA            # radial TF radius, m
GAMMA = R_PERP / R_Z                              # omega_z / omega_perp
NP = 8 * math.pi / 15 * N0 * R_PERP**2 * R_Z      # atoms giving N0 at the centre

BASE = SimulationConfig(
    Np=NP, m=M, omega=OMEGA, a0=A0,
    a02=A02,                                     # static part on in the ground state too
    up=5.5e-6, N=100, up_z=60e-6, Nz=1152,       # dx = 0.110 um, dz = 0.104 um
    absorb_width=1.0e-6, absorb_width_z=5e-6,    # layers start 3.4 healing-tail lengths
    absorb_rate=150.0,                           # past the TF edge; ~e^-5 per crossing radially
    sigma=2.5e-6, z_scale=GAMMA,                 # elongated Gaussian to start ITE
    gamma=GAMMA, imag_gamma=GAMMA,
    g2_mod_amp=AMP, g2_mod_freq=1.0,             # set below
    seed_amp=1e-4, seed_rng=1,
    **timing(T_RUN, DTAU, OMEGA),
    imag_dtau=5e-4, imag_max_steps=60_000, tolerance=1e-11,
    cutoff="Hard Cutoff", cutoff_kc=1.85e7,      # above k_res = 1.65e7; Nyquist 2.86e7
    include_g0=True, include_g2=True, high_precision=True,
    track_waist=True, track_modes=True,
)


def local(cfg, k, rho, P2=1.0):
    """(eps, w_B, Gamma) in units of omega for |k| (m^-1) at unitless density rho."""
    b = dep.beta(density_si(cfg, rho), cfg.a02)
    eps = 0.5 * (k * cfg.l)**2
    wB = math.sqrt(eps * (eps * (1 - b * P2) + 2 * rho * cfg.G0))
    return eps, wB, eps**2 * cfg.g2_mod_amp * b * abs(P2) / (4 * wB)


def run(k):
    W = 2 * local(BASE, k, tf_peak_density(BASE))[1]
    return replace(BASE, g2_mod_freq=W, kspace_band=(0.8 * k, 1.25 * k))


RUNS = {"z22_60ms": run(K22)}

DESCRIPTIONS = {k: (f"cigar trap (R_z = {R_Z*1e6:g} um), a02(t) = {c.a02:.3g} "
                    f"(1 + {c.g2_mod_amp:g} sin(W t)), W = {c.g2_mod_freq:.2f} omega")
                for k, c in RUNS.items()}


def preflight(cfg):
    rho0 = tf_peak_density(cfg)
    R = cfg.tf_radius
    print("\npredictions (local uniform gas on the Thomas-Fermi profile)")
    print(f"  trap {cfg.omega/2/math.pi:.0f} Hz radial x {cfg.omega*cfg.gamma/2/math.pi:.2f} Hz "
          f"axial, Np = {cfg.Np:.3g}; TF radii {R*1e6:.2f} um (radial), {R/cfg.gamma*1e6:.1f} um (z); "
          f"box +/-{cfg.up*1e6:g} x +/-{cfg.half_z*1e6:g} um; mu = {rho0*cfg.G0:.2f} hbar w")
    print(describe_depletion(cfg, rho0, "at the centre, time-averaged a02"))
    print(describe_depletion(replace(cfg, a02=cfg.a02 * (1 + cfg.g2_mod_amp)), rho0,
                             f"at the centre, peak a02 = {cfg.a02*(1+cfg.g2_mod_amp):.3g}"))
    w40 = 2 * math.pi * 40 / cfg.omega            # omega_40 in units of omega
    for label, c in RUNS.items():
        k = c.kspace_band[0] / 0.8
        eps, wB, G = local(c, k, rho0)
        vg = k * c.l                               # d w_B / dk at eps >> mu, units l omega
        loss = vg / (R / c.gamma / c.l)
        Geff = G - loss
        T = c.ev_time / c.tau
        print(f"  {label}: W = {c.g2_mod_freq:.2f} omega ({c.g2_mod_freq*c.omega/2/math.pi:.0f} Hz), "
              f"k = {k:.3g} m^-1 (period {2*math.pi/k*1e6:.3f} um), T = {c.ev_time*1e3:.0f} ms")
        print(f"     centre Gamma {G:.3f} omega ({G/w40:.2f} omega_40); escape loss v_g/R_z "
              f"{loss:.3f} ({loss/w40:.2f} omega_40); expected ~{Geff:.3f} omega "
              f"(e-fold {1e3/(Geff*c.omega):.2f} ms, {Geff*T:.0f} e-folds in the run)")
        tz = (c.absorb_width_z * 1e6 / (vg * c.l / c.tau * 1e6))
        print(f"     absorber: a wave crosses the z layer in {tz*1e3:.2f} ms, amplitude "
              f"x e^-{0.5*c.absorb_rate*tz/c.tau:.0f}; the radial layer x e^-"
              f"{0.5*c.absorb_rate*c.absorb_width/(vg*c.l):.0f} (at normal incidence)")


def main(out=None, device=None, only=None, dry_run=False, smoke=False):
    return run_study(NAME, RUNS, out=out, device=device, only=only, dry_run=dry_run,
                     smoke=smoke, descriptions=DESCRIPTIONS, preflight=preflight,
                     separate_ground_states=True,
                     zoom=6.0)       # difference GIFs: the central +/-5.6 um (the whole
                                     # cigar is 120 um long; its stripes are 0.38 um)


if __name__ == "__main__":
    cli(main, __doc__)
