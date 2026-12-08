"""Machinery shared by every study: ground states, paired runs, GIFs, the CLI.

A study module defines its runs as a dict {label: SimulationConfig} and calls
`run_study`. Each label becomes a PAIR of runs from the same ground state, on
the same grid, with the same dt: the run as configured ("g2") and a control
with a02 = 0 ("ctl"). The code is deterministic, so the difference between the
two is what g2 does.

Layout on disk, under <out>/<study>/:
    <label>/g2/run.npz
    <label>/ctl/run.npz
    <label>/gifs/g2_density_xy.gif, g2_density_xz.gif,
                 ctl_density_xy.gif, ctl_density_xz.gif,
                 diff_xz.gif, diff_xy.gif
and ground states are cached in <out>/ground_states/.
"""
from __future__ import annotations

import argparse
import math
import time
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .. import depletion as dep
from .. import plotting, storage
from ..cutoff import make_cutoff
from ..diagnostics import NormMonitor, Recorder
from ..evolution import ImaginaryTimeEvolution, RealTimeEvolution
from ..grid import Grid
from ..interactions import make_terms
from ..potentials import absorber_mask, make_potential

COARSE_ITE_DTAU = 5e-3      # first ITE stage; the fine stage uses cfg.imag_dtau
FRAMES_PER_RUN = 150        # ~10 s of GIF at 15 fps
SAMPLES_PER_RUN = 2000      # energy/waist/mode samples per run (cheap)
GIF_FPS = 15
GIF_SCALE = "power"


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def timing(ev_time, dtau, omega) -> dict:
    """ev_time rounded to a whole number of steps of unitless size dtau."""
    n = int(round(ev_time * omega / dtau))
    return dict(ev_time=n * dtau / omega, time_steps=n)


def control_of(cfg):
    """The paired control: identical except the g2 term is absent."""
    return replace(cfg, a02=0.0, a02_initial=0.0, g2_ramp="none", g2_mod_amp=0.0)


# ---------------- predictions ----------------

def tf_peak_density(cfg) -> float:
    """Thomas-Fermi central density of the harmonic ground state (unitless)."""
    mu = 0.5 * (cfg.tf_radius / cfg.l)**2
    return mu / cfg.G0


def mean_density(cfg) -> float:
    """Mean density of a gas filling the whole periodic box (unitless)."""
    return 1.0 / ((2 * cfg.up / cfg.l)**2 * (2 * cfg.half_z / cfg.l))


def instability(cfg, rho) -> dict:
    """Bogoliubov estimate for modes along z at density rho (see CLAUDE.md).

    chi = 4 rho G2 must exceed 3/2. Above it, k_on < k < k_c grows, fastest at
    the cutoff k_c (the k^2 kernel has no UV scale)."""
    chi = 4 * rho * cfg.G2
    out = dict(rho=rho, chi=chi, unstable=chi > 1.5, k_on=math.inf, rate=0.0,
               kc=(cfg.cutoff_kc * cfg.l) if cfg.cutoff_kc else math.nan)
    if chi > 1.5:
        C = 0.5 - (4 / 3) * rho * cfg.G2
        out["k_on"] = math.sqrt(2 * rho * cfg.G0 / -C)
        kc = out["kc"]
        if kc > out["k_on"]:
            out["rate"] = math.sqrt((kc**2 / 2) * (-C * kc**2 - 2 * rho * cfg.G0))
    return out


def describe_instability(cfg, rho, where="") -> str:
    I = instability(cfg, rho)
    s = (f"  {where}: rho = {rho:.3e}, chi = 4 rho G2 = {I['chi']:.2f} "
         f"(threshold 1.5) -> {'UNSTABLE' if I['unstable'] else 'stable'}")
    if I["unstable"]:
        l = cfg.l
        s += (f"\n    band k_on = {I['k_on']:.2f}/l ({I['k_on']/l:.2e} m^-1) .. "
              f"k_c = {I['kc']:.2f}/l ({I['kc']/l:.2e} m^-1)")
        if I["rate"] > 0:
            r = I["rate"] * cfg.omega
            s += (f"\n    rate at k_c = {I['rate']:.1f} omega, e-folding {1e3/r:.3f} ms, "
                  f"onset from round-off (30-37 e-folds) ~{30e3/r:.2f}-{37e3/r:.2f} ms")
        else:
            s += "\n    cutoff is below the band edge: nothing on the grid can grow"
    return s


DEPLETION_R0 = (1e-9, 10e-9)    # range of the anisotropic interaction, m (Lam = 1/r0)


def density_si(cfg, rho) -> float:
    """Unitless density (psi normalised to 1 in l^3 units) -> atoms per m^3."""
    return rho * cfg.Np / cfg.l**3


def describe_depletion(cfg, rho, where="", r0s=DEPLETION_R0) -> str:
    """The note's Bogoliubov depletion at density rho, for Lam = 1/r0.

    Analytic, not measured: the GPE has no quantum depletion. It checks the
    GPE's premise. Lam = 1/r0 is the PHYSICAL range, not the simulation cutoff."""
    n = density_si(cfg, rho)
    parts = []
    for r0 in r0s:
        d = dep.depletion(n, cfg.a0, cfg.a02, cfg.m, 1 / r0)
        parts.append(f"r0 = {r0*1e9:g} nm: " + ("undefined (beta > 1)" if d["unstable"]
                                                else f"{d['nex_over_n']:.2e}"))
    b = dep.beta(n, cfg.a02)
    return (f"  depletion {where}: n = {n*1e-6:.3g} cm^-3, beta = {b:.3f}"
            f" ({'UNSTABLE, > 1' if b > 1 else 'stable, < 1'}); n_ex/n "
            + ", ".join(parts) + f"  (s-wave alone {dep.depletion(n, cfg.a0, 0, cfg.m, 1)['swave']:.2e})")


def t4_minutes(N, steps, nz=None) -> float:
    """Rough T4 wall time, calibrated at N=256 (212 ms/step) and N=320."""
    p = N * N * (nz or N)
    p0 = 320**3
    return 0.431 * (p * math.log(p)) / (p0 * math.log(p0)) * steps / 60


# ---------------- ground state ----------------

def ground_state(cfg, grid, cutoff, root, device):
    """Converged ground state for cfg (g2 held at its initial value, static
    trap), from the cache when the physics matches. Returned on the CPU."""
    path = storage.ground_state_path(cfg, root=Path(root) / "ground_states")
    if path.exists():
        try:
            psi, meta = storage.load_ground_state(path, cfg, "cpu")
        except Exception as e:           # truncated / unreadable file: recompute
            warnings.warn(f"could not read cached ground state {path.name} "
                          f"({type(e).__name__}: {e}); recomputing it.", RuntimeWarning)
        else:
            print(f"  ground state from cache: E = {meta['final_energy']:.8f}, "
                  f"{meta['steps']} steps ({path.name})")
            return psi

    terms = make_terms(cfg, grid, cutoff, stage="imag")
    names = [t.name for t in terms]
    V = make_potential(cfg, grid, stage="imag")
    psi = grid.gaussian().to(device)
    stages = ((COARSE_ITE_DTAU, max(1e-7, cfg.tolerance), 20_000, "coarse"),
              (cfg.imag_dtau, cfg.tolerance, cfg.imag_max_steps, "fine"))
    for dtau, tol, max_steps, tag in stages:
        rec = Recorder.energies_only(names, dt=dtau, measure_every=100)
        ite = ImaginaryTimeEvolution(grid, V, terms, dtau=dtau, max_steps=max_steps,
                                     recorder=rec, tolerance=tol,
                                     measure_every=100, check_every=100)
        t0 = time.perf_counter()
        psi = ite.run(psi)
        print(f"  ITE {tag:6s} dtau={dtau:g}: {ite.steps_taken} steps, "
              f"{(time.perf_counter() - t0)/60:.1f} min, converged = {ite.converged}")
    if not ite.converged:
        warnings.warn("fine ITE stage did not converge; NOT caching this ground "
                      "state. Raise imag_max_steps.", RuntimeWarning)
    else:
        storage.save_ground_state(path, psi, cfg, converged=True,
                                  final_energy=rec.last_total(), steps=ite.steps_taken)
    return psi.cpu()


def check_ground_state(cfg, grid, psi_cpu, *, periodic=False):
    psi = psi_cpu.to(grid.device)          # grid axes live on the device
    rho = torch.abs(psi)**2
    peak = rho.max().item()
    m = grid.second_moments(psi).cpu().numpy()
    xi = grid.healing_length(psi)
    print(f"  <x2>,<y2>,<z2> = {m[0]:.4f}, {m[1]:.4f}, {m[2]:.4f} l^2   "
          f"peak density {peak:.3e}")
    if not periodic:
        edge = max(rho[0].max(), rho[:, 0].max(), rho[:, :, 0].max()).item() / peak
        print(f"  edge density {edge:.1e} of peak" +
              ("" if edge < 1e-6 else "   <-- box too small"))
    print(f"  healing length xi = {xi:.3f} l, dx/xi = {grid.dxu/xi:.2f}" +
          ("" if grid.dxu / xi < 1 else "   <-- under-resolved"))
    if cfg.a02:
        print(describe_depletion(cfg, peak, "at the peak density"))
    return peak


def seed_noise(cfg, grid):
    """Deterministic complex noise at |k| < seed_kmax, with integral |eta|^2 dV
    = seed_amp^2 (psi has norm 1). Returned on the CPU. A run and its control
    get the identical field, so the noise cancels in the difference."""
    kmax = cfg.seed_kmax or cfg.cutoff_kc
    rng = np.random.default_rng(cfg.seed_rng)
    shape = grid.shape
    eta_k = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    if kmax:
        K2 = grid.K2.cpu().numpy()
        eta_k[K2 > (kmax * cfg.l)**2] = 0.0
    eta = np.fft.ifftn(eta_k)
    eta *= cfg.seed_amp / math.sqrt(np.sum(np.abs(eta)**2) * grid.dV)
    return torch.from_numpy(eta).to(grid.complex_dtype)


def seeded(cfg, grid, psi_cpu):
    """psi_0 plus the seed noise, renormalised. Unchanged if seed_amp = 0."""
    if not cfg.seed_amp:
        return psi_cpu
    psi = psi_cpu + seed_noise(cfg, grid)
    return psi / torch.sqrt(torch.sum(torch.abs(psi)**2) * grid.dV)


# ---------------- real time ----------------

def kspace_masks(cfg, grid):
    """Momentum-space regions whose share of the atoms is recorded every
    measurement. In a periodic cell the condensate sits at k = 0 (plus, with a
    lattice, its harmonics k = n G along the lattice axes), so 1 minus these is
    the GPE's non-condensate fraction: atoms the dynamics moved elsewhere.
    Not meaningful in a harmonic trap, where the condensate is spread over k.

    cfg.kspace_band = (kmin, kmax) adds, for any trap, the share in that |k|
    shell: "band", and its parts within ~25 deg of the z axis ("band_z",
    |cos| > 0.9) and within ~17 deg of the xy plane ("band_perp", |cos| < 0.3)."""
    masks = {}
    if cfg.kspace_band is not None:
        K = torch.sqrt(grid.kx3**2 + grid.ky3**2 + grid.kz3**2) / cfg.l   # m^-1
        kmin, kmax = cfg.kspace_band
        band = (K >= kmin) & (K <= kmax)
        cos2 = (grid.kz3 / cfg.l)**2 / torch.clamp(K**2, min=1e-30)
        masks["band"] = band.to(grid.real_dtype)
        masks["band_z"] = (band & (cos2 > 0.81)).to(grid.real_dtype)
        masks["band_perp"] = (band & (cos2 < 0.09)).to(grid.real_dtype)
    if cfg.trap_kind not in ("none", "lattice"):
        return masks
    L = [2 * cfg.up / cfg.l] * 2 + [2 * cfg.half_z / cfg.l]  # box sides, units of l
    idx = [torch.round(k * Li / (2 * math.pi)).to(torch.int64)
           for k, Li in zip((grid.kx3, grid.ky3, grid.kz3), L)]   # integer mode numbers
    zero = (idx[0] == 0) & (idx[1] == 0) & (idx[2] == 0)
    masks = {"k0": zero.to(grid.real_dtype), **masks}
    if cfg.trap_kind == "lattice":
        sites = round(2 * cfg.up / cfg.lattice_spacing)
        on = torch.ones((1, 1, 1), dtype=torch.bool, device=grid.device)
        for i, a in enumerate("xyz"):
            on = on & ((idx[i] % sites == 0) if a in cfg.lattice_axes else (idx[i] == 0))
        masks["k0+lattice"] = on.to(grid.real_dtype)
    return masks


def run_one(cfg, grid, cutoff, psi0_cpu, run_dir, device, *, description=""):
    """One real-time run from psi0, saved to run_dir/run.npz. Skips if done."""
    run_dir = Path(run_dir)
    if (run_dir / "run.npz").exists():
        print(f"  [{run_dir.parent.name}/{run_dir.name}] already done, skipping")
        return run_dir / "run.npz"

    measure_every = max(1, cfg.time_steps // SAMPLES_PER_RUN)
    n_meas = cfg.time_steps // measure_every + 1
    frame_stride = max(1, n_meas // FRAMES_PER_RUN)

    terms = make_terms(cfg, grid, cutoff, stage="real")
    rec = Recorder([t.name for t in terms], measure_every=measure_every, dt=cfg.dt,
                   track_modes=True, track_frames=True, frame_stride=frame_stride,
                   track_waist=True, grid=grid, kspace_masks=kspace_masks(cfg, grid))
    rte = RealTimeEvolution(grid, make_potential(cfg, grid, stage="real"), terms,
                            dtau=cfg.dtau, max_steps=cfg.time_steps, recorder=rec,
                            measure_every=measure_every,
                            absorber=absorber_mask(cfg, grid, cfg.dtau),
                            monitors=[] if cfg.absorb_rate else [NormMonitor(grid)])
    print(f"  [{run_dir.parent.name}/{run_dir.name}] a02 = {cfg.a02:.2e}, "
          f"{cfg.time_steps} steps, N = {cfg.N}, measure every {measure_every}, "
          f"frame every {frame_stride * measure_every} steps")
    t0 = time.perf_counter()
    psi = rte.run(psi0_cpu.to(device))
    elapsed = time.perf_counter() - t0
    path = storage.save_run(run_dir, cfg, grid, rec, description=description,
                            psi_final=psi.cpu().numpy().astype(np.complex64))
    E = rec.energies()[:, -1]
    print(f"  done in {elapsed/60:.1f} min ({1e3*elapsed/cfg.time_steps:.1f} ms/step); "
          f"final norm {grid.unitless_norm(psi).item():.12f}, "
          f"total-energy change {abs(E[-1]-E[0])/abs(E[0]):.1e}")
    del rte, rec, psi, terms
    if device == "cuda":
        torch.cuda.empty_cache()
    return path


def make_gifs(pair_dir, *, zoom=None):
    """Density GIFs for both runs and (g2 - control) difference GIFs."""
    pair_dir = Path(pair_dir)
    gif_dir = pair_dir / "gifs"
    _, a = storage.load_run(pair_dir / "g2" / "run.npz")
    _, b = storage.load_run(pair_dir / "ctl" / "run.npz")
    written = []
    for tag, arrays in (("g2", a), ("ctl", b)):
        written += plotting.density_gifs(arrays, gif_dir, scale=GIF_SCALE, fps=GIF_FPS,
                                         prefix=f"{tag}_", zoom=zoom,
                                         title=f"{pair_dir.name} [{tag}]  ").values()
    for plane in ("xz", "xy"):
        written.append(plotting.difference_gif(a, b, gif_dir / f"diff_{plane}.gif",
                                               plane=plane, zoom=zoom, fps=GIF_FPS))
    return written


def run_pair(label, cfg, study_dir, gs_root, device, *, periodic=False, zoom=None,
             description="", separate_ground_states=False):
    """Ground state, then the g2 run and its a02 = 0 control, then the GIFs.

    separate_ground_states=False: both runs start from cfg's ground state (the
    usual g2-off ground state followed by a g2 quench). True: each run starts
    from its OWN ground state (g2 on for the g2 run, off for the control), so
    neither is quenched - use it when g2 is weak and a quench transient would
    be as large as the effect. Either way both get the same seed noise."""
    pair_dir = Path(study_dir) / label
    print(f"\n=== {label} ===")
    ctl = control_of(cfg)
    grid = Grid(cfg, device)
    cutoff = make_cutoff(cfg, grid)
    psi0 = ground_state(cfg, grid, cutoff, gs_root, device)
    peak = check_ground_state(cfg, grid, psi0, periodic=periodic)
    print(describe_instability(cfg, peak, "at the ground state's peak density"))
    if separate_ground_states:
        print("  control ground state (a02 = 0):")
        psi0_ctl = ground_state(ctl, grid, cutoff, gs_root, device)
        check_ground_state(ctl, grid, psi0_ctl, periodic=periodic)
    else:
        psi0_ctl = psi0

    run_one(cfg, grid, cutoff, seeded(cfg, grid, psi0), pair_dir / "g2", device,
            description=f"{label}: {description}")
    run_one(ctl, grid, cutoff, seeded(ctl, grid, psi0_ctl), pair_dir / "ctl", device,
            description=f"{label} control (a02 = 0): {description}")
    gifs = make_gifs(pair_dir, zoom=zoom)
    print("  GIFs:", *[str(g) for g in gifs], sep="\n    ")
    del grid, cutoff, psi0
    if device == "cuda":
        torch.cuda.empty_cache()
    return pair_dir


# ---------------- driving a study ----------------

def smoke_version(cfg):
    """A tiny, fast version of cfg for testing the pipeline on a CPU."""
    N = 32
    Nz = None if cfg.up_z is None else max(N, round(N * cfg.up_z / cfg.up))
    kmax = math.pi * N / (2 * cfg.up)
    kc = min(cfg.cutoff_kc or math.inf, 0.4 * kmax)
    sk = min(cfg.seed_kmax, kc) if cfg.seed_kmax else None
    return replace(cfg, N=N, Nz=Nz, cutoff_kc=kc, seed_kmax=sk, ev_time=cfg.ev_time * 60 / cfg.time_steps,
                   time_steps=60, tolerance=1e-6, imag_max_steps=5000)


def run_study(name, runs, *, out=None, device=None, only=None, dry_run=False,
              smoke=False, periodic=False, zoom=None, descriptions=None, preflight=None,
              separate_ground_states=False):
    """Run every pair in `runs` ({label: cfg}), or just the labels in `only`."""
    device = device or default_device()
    out = Path(out) if out else Path("storage")
    if only:
        unknown = set(only) - set(runs)
        if unknown:
            raise ValueError(f"unknown run labels {sorted(unknown)}; "
                             f"choose from {list(runs)}")
        runs = {k: v for k, v in runs.items() if k in only}
    if smoke:
        runs = {k: smoke_version(v) for k, v in runs.items()}
        name = f"{name}_smoke"
    descriptions = descriptions or {}

    print(f"study {name}: {len(runs)} pairs -> {out / name}   (device {device})")
    first = next(iter(runs.values()))
    first.print_summary()
    if preflight:
        preflight(first)
    total = 0.0
    print("\nruns (each is a g2 run + an a02 = 0 control)")
    for label, cfg in runs.items():
        m = 2 * t4_minutes(cfg.N, cfg.time_steps, cfg.nz)
        total += m
        print(f"  {label:22s} N={cfg.N:4d} steps={cfg.time_steps:6d} "
              f"dt={cfg.dt*1e6:.3f} us  T={cfg.ev_time*1e3:.2f} ms  ~{m:4.0f} T4-min")
    print(f"  {'total':22s} ~{total/60:.1f} T4-hours (+ ground states)")
    if dry_run:
        return None

    study_dir = out / name
    done = {}
    for label, cfg in runs.items():
        done[label] = run_pair(label, cfg, study_dir, out, device, periodic=periodic,
                               zoom=zoom, description=descriptions.get(label, ""),
                               separate_ground_states=separate_ground_states)
    return done


def cli(main, doc):
    """argparse front end shared by all studies."""
    p = argparse.ArgumentParser(description=doc,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=None, help="output root (default ./storage)")
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    p.add_argument("--only", nargs="+", default=None, help="run only these labels")
    p.add_argument("--dry-run", action="store_true",
                   help="print configs, predictions and cost; run nothing")
    p.add_argument("--smoke", action="store_true",
                   help="tiny N=32, 60-step version, to test the pipeline")
    a = p.parse_args()
    main(out=a.out, device=a.device, only=a.only, dry_run=a.dry_run, smoke=a.smoke)
