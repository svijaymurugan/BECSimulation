"""Conservation laws the simulation must obey, whatever the parameters."""
import math

import numpy as np
import torch
from pathlib import Path

import torch
from newsim.config import SimulationConfig 
from newsim.grid import Grid
from newsim.cutoff import make_cutoff 
from newsim.interactions import make_terms
from newsim.potentials import make_potential 
from newsim.evolution import RealTimeEvolution, ImaginaryTimeEvolution
from newsim.diagnostics import Recorder, NormMonitor
from newsim import storage, plotting
from dataclasses import replace
from newsim.ramps import Ramp, RAMP_KINDS
from newsim.interactions import RampedTerm, ContactTerm

HBAR = 1.054571817e-34


def small(**overrides):
    """A grid that is tiny but still resolves the physics.

    l = 1.486 um for these constants, so:
        up = 7.5e-6  ->  box = +/-5.0 l   (tails fit)
        N  = 32      ->  dx  = 0.32 l     (Gaussian resolved)
    Do NOT shrink `up` and `N` together without rechecking both ratios.
    """
    params = dict(Np=1e5, m=1.9e-25, omega=2 * math.pi * 40,
                  a0=2e-9, a02=0.0,
                  up=7.5e-6, N=32, sigma=2 * 1.486e-6,
                  ev_time=3e-4, time_steps=300*2,
                  include_g0=False, include_g2=False,
                  cutoff="No Cutoff", init_type="Gaussian",
                  imag_dtau=5e-3/2, imag_max_steps=20_000, tolerance=1e-12)
    params.update(overrides)
    return SimulationConfig(**params)


def build(cfg, kind="real", device="cpu"):
    grid   = Grid(cfg, device)
    cutoff = make_cutoff(cfg, grid)
    terms  = make_terms(cfg, grid, cutoff)
    rec    = Recorder([t.name for t in terms], track_modes=False)
    if kind == "real":
        ev = RealTimeEvolution(grid, make_potential(cfg, grid, cfg.gamma), terms,
                               dtau=cfg.dtau, max_steps=cfg.time_steps, recorder=rec)
    else:
        ev = ImaginaryTimeEvolution(grid, make_potential(cfg, grid, cfg.imag_gamma),
                                    terms, dtau=cfg.imag_dtau,
                                    max_steps=cfg.imag_max_steps,
                                    tolerance=cfg.tolerance, recorder=rec)
    return grid, ev, rec


# ---------------- 1. norm conservation ----------------

def test_real_time_conserves_norm():
    """Real-time evolution is unitary. Nothing else needs to be true for this."""
    cfg = small(include_g0=True, a02=5e-23, include_g2=True, cutoff="Hard Cutoff")
    grid, ev, _ = build(cfg, "real")
    psi = ev.run(grid.gaussian().to(grid.device))
    assert np.isclose(grid.unitless_norm(psi).item(), 1.0, rtol=1e-10)


# ---------------- 2. energy conservation ----------------

def test_static_trap_conserves_energy():
    """A time-independent Hamiltonian conserves its own expectation value.

    Strang splitting is second order, so drift scales as O(dtau^2).
    Measured: 2.02e-8 at dtau=2.51e-4, with ratios 3.99/4.00 under halving.
    The 1e-7 bound is ~5x headroom at the test's dtau; if you change
    time_steps or ev_time, rescale it as (dtau_new/2.51e-4)^2 * 2e-8.
    """
    cfg = small(include_g0=True, modulation_amp=0.0)
    _, ev, rec = build(cfg, "real")
    grid = ev.grid
    ev.run(grid.gaussian().to(grid.device))
    total = rec.energies()[:, -1]
    drift = abs(total[-1] - total[0]) / abs(total[0])
    assert drift < 1e-7, f"energy drifted by {drift:.2e}"

def test_static_trap_conserves_energy_with_g2():
    """Same as above but with the quadrupole term active - exercises the
    cutoff and the k-space multiplier, which nothing else checks."""
    cfg = small(include_g0=True, include_g2=True, a02=5e-23,
                cutoff="Hard Cutoff", modulation_amp=0.0)
    _, ev, rec = build(cfg, "real")
    grid = ev.grid
    ev.run(grid.gaussian().to(grid.device))
    total = rec.energies()[:, -1]
    drift = abs(total[-1] - total[0]) / abs(total[0])
    assert drift < 1e-6, f"energy drifted by {drift:.2e}"


# ---------------- 3. the analytic ground state ----------------

def test_noninteracting_ground_state_energy():
    """With no interactions, the 3-D isotropic HO ground state has E = 3/2 hw."""
    cfg = small(include_g0=False, include_g2=False, a02=0.0, gamma=1.0,
                imag_gamma=1.0)
    grid, ev, rec = build(cfg, "imag")
    ev.run(grid.gaussian().to(grid.device))
    assert ev.converged, "ITE never converged - raise imag_max_steps"
    print(rec.last_total())
    assert np.isclose(rec.last_total(), 1.5, rtol=1e-3)


def test_noninteracting_ground_state_shape():
    """...and its density is exp(-r^2) in oscillator units."""
    cfg = small(include_g0=False, include_g2=False, a02=0.0)
    grid, ev, _ = build(cfg, "imag")
    psi = ev.run(grid.gaussian().to(grid.device))

    r2 = (grid.ux3**2 + grid.uy3**2 + grid.uz3**2).expand(grid.shape)
    expected = torch.exp(-r2)
    expected = expected / (torch.sum(expected) * grid.dV)
    actual = torch.abs(psi)**2 / (torch.sum(torch.abs(psi)**2) * grid.dV)
    assert torch.max(torch.abs(actual - expected)).item() < 1e-4


# ---------------- 4. the virial relation (contact only) ----------------

def test_virial_relation():
    """For a stationary contact-interacting state: 2E_kin - 2E_trap + 3E_int = 0.

    Only holds with g2 switched off - the quadrupole term scales differently
    under the dilation this theorem is built on.
    """
    cfg = small(include_g0=True, include_g2=False, a02=0.0,
                up=2.0e-5, N=64, imag_dtau=6.25e-4)  
    grid, ev, rec = build(cfg, "imag")
    ev.run(grid.gaussian().to(grid.device))
    e = rec.energies()[-1]
    cols = rec.columns
    kin  = e[cols.index("kinetic")]
    trap = e[cols.index("potential")]
    inter = e[cols.index("g0 (contact)")]
    residual = 2 * kin - 2 * trap + 3 * inter
    assert abs(residual) / abs(trap) < 1e-2

def test_virial_relation_noninteracting():
    """2K - 2V = 0 exactly in the continuum. Tight tolerance: this checks the
    virial machinery itself, not the nonlinear scheme."""
    cfg = small(include_g0=False, include_g2=False, a02=0.0)
    grid, ev, rec = build(cfg, "imag")
    ev.run(grid.gaussian().to(grid.device))
    e = rec.energies()[-1]
    cols = rec.columns
    kin  = e[cols.index("kinetic")]
    trap = e[cols.index("potential")]
    assert abs(2*kin - 2*trap) / abs(trap) < 1e-5



def test_ramp_endpoints():
    """Every ramp profile is exactly 0 before start and reaches 1 by the end
    (exponential only asymptotically)."""
    for kind in RAMP_KINDS:
        if kind == "none":
            continue
        r = Ramp(kind, start=1.0, duration=2.0)
        assert r(0.5) == 0.0, kind
        if kind == "exponential":
            assert math.isclose(r(1.0 + 20 * 2.0), 1.0, rel_tol=1e-8)
        else:
            assert math.isclose(r(3.0), 1.0), kind


def test_ramped_term_scales_from_initial_to_one():
    term = RampedTerm(ContactTerm(1.0), Ramp("linear", start=1.0, duration=1.0),
                      initial=0.25)
    assert term.scale(0.0) == 0.25
    assert math.isclose(term.scale(1.5), 0.625)
    assert term.scale(3.0) == 1.0


def test_imag_stage_holds_g2_at_initial_value():
    base = small(include_g2=True, a02=5e-23, g2_ramp="linear", g2_ramp_time=1e-3)
    grid = Grid(base, "cpu")
    cutoff = make_cutoff(base, grid)
    names = lambda c, s: [t.name for t in make_terms(c, grid, cutoff, stage=s)]
    assert "g2 (quadrupole)" not in names(base, "imag")                 # starts at 0
    assert "g2 (quadrupole)" in names(replace(base, a02_initial=5e-28), "imag")
    assert "g2 (quadrupole)" in names(base, "real")


def test_ramped_g2_is_off_before_start():
    cfg = small(include_g0=True, include_g2=True, a02=5e-23, cutoff="Hard Cutoff",
                g2_ramp="smoother", g2_ramp_start=1.0, g2_ramp_time=1e-3)
    _, ev, rec = build(cfg, "real")
    ev.run(ev.grid.gaussian().to(ev.grid.device))
    col = rec.columns.index("g2 (quadrupole)")
    assert np.all(rec.energies()[:, col] == 0.0)


def test_ground_state_key_with_ramps():
    """Ramp shape and timing share a ground state; the starting a02 does not."""
    a = small(include_g2=True, a02=5e-23, g2_ramp="linear", g2_ramp_time=1e-3)
    b = replace(a, g2_ramp="smooth", g2_ramp_time=5e-3, g2_ramp_start=2e-3)
    c = replace(a, g2_ramp="none")
    d = replace(a, a02_initial=5e-28)
    assert a.ground_state_key() == b.ground_state_key()
    assert a.ground_state_key() != c.ground_state_key()
    assert a.ground_state_key() != d.ground_state_key()

def test_ramped_g2_acts_on_the_wavefunction():
    """After the ramp, g2 must change psi itself - not just the reported energy.
    Catches the propagation path calling field(psi) without the time.
    """
    cfg = small(include_g0=True, include_g2=True, a02=5e-23, cutoff="Hard Cutoff",
                g2_ramp="quench", g2_ramp_start=0.0)
    _, ev_on, _ = build(cfg, "real")
    psi_on = ev_on.run(ev_on.grid.gaussian().to(ev_on.grid.device))

    cfg_off = replace(cfg, include_g2=False, a02=0.0, g2_ramp="none")
    _, ev_off, _ = build(cfg_off, "real")
    psi_off = ev_off.run(ev_off.grid.gaussian().to(ev_off.grid.device))

    diff = (torch.abs(psi_on - psi_off).max()
            / torch.abs(psi_off).max()).item()
    assert diff > 1e-6, f"g2 changed psi by only {diff:.1e} - is it in the propagation?"



# ---------------- pipeline guards ----------------

def test_ite_potential_ignores_drives():
    """The ground-state search must see a static trap: modulation, gamma
    modulation and box squeezing are real-time drives, and none of them is in
    the ground-state cache key."""
    for over in (dict(modulation_amp=0.1, modulation_freq=2.0),
                 dict(gamma_mod_amp=0.1, gamma_mod_freq=1.4),
                 dict(trap_kind="box", box_squeeze="linear", box_squeeze_time=1e-3,
                      box_squeeze_to=0.8)):
        cfg = small(**over)
        grid = Grid(cfg, "cpu")
        assert make_potential(cfg, grid, stage="imag").is_static, over
        assert not make_potential(cfg, grid, stage="real").is_static, over
        undriven = small(**{k: v for k, v in over.items() if k == "trap_kind"})
        assert undriven.ground_state_key() == cfg.ground_state_key(), over


def test_recorder_reuse_raises():
    cfg = small(time_steps=20)
    grid, ev, rec = build(cfg, "real")
    ev.run(grid.gaussian())
    try:
        ev.run(grid.gaussian())
    except RuntimeError:
        return
    raise AssertionError("re-running with a used Recorder should raise")


def test_time_dependent_step_is_second_order():
    """With a modulated trap the splitting must stay O(dtau^2): the second
    half-kick uses V(t + dtau). Error against a fine reference must fall ~4x
    per halving (it fell ~2x when both half-kicks used V(t))."""
    def final(steps):
        cfg = small(N=16, up=6e-6, include_g0=True, modulation_amp=0.3,
                    modulation_freq=3.0, ev_time=2e-3, time_steps=steps)
        grid, ev, _ = build(cfg, "real")
        return ev.run(grid.gaussian())
    ref = final(1600)
    errs = [torch.abs(final(n) - ref).max().item() for n in (50, 100, 200)]
    ratios = [errs[0] / errs[1], errs[1] / errs[2]]
    assert all(3.3 < r < 4.7 for r in ratios), f"errors {errs}, ratios {ratios}"


def test_lattice_potential():
    cfg = small(trap_kind="lattice", lattice_axes="z", lattice_spacing=1.5e-6,
                lattice_depth=4.0)                      # 2*up = 15 um = 10 sites
    grid = Grid(cfg, "cpu")
    V = make_potential(cfg, grid).__call__(0.0)
    E_R = 0.5 * (math.pi * cfg.l / cfg.lattice_spacing)**2
    assert V.shape == (1, 1, cfg.nz)                    # depends on z only
    assert math.isclose(V.max().item(), 4.0 * E_R, rel_tol=1e-2)
    assert V.min().item() < 1e-9 * E_R + 1e-12          # a site sits on a grid point
    # periodic: the value just past the last grid point equals the first
    d = cfg.lattice_spacing / cfg.l
    z_next = grid.uz[-1] + grid.dzu
    assert math.isclose(4.0 * E_R * math.sin(math.pi * z_next / d)**2,
                        V[0, 0, 0].item(), abs_tol=1e-9)
    # lattice parameters are part of the ground-state identity
    assert cfg.ground_state_key() != replace(cfg, lattice_depth=5.0).ground_state_key()
    assert cfg.ground_state_key() != replace(cfg, lattice_axes="x").ground_state_key()
    # a non-integer number of sites is rejected
    try:
        small(trap_kind="lattice", lattice_spacing=1.4e-6, lattice_depth=1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("non-integer site count should be rejected")


def test_studies_import_and_validate():
    """Every study module imports and builds valid configs (no GPU needed)."""
    from newsim.studies import modulated_unstable, lattice_periodic
    for mod in (modulated_unstable, lattice_periodic):
        assert mod.RUNS and callable(mod.main)

'''
cfg = small(include_g0=True, include_g2=False, a02=0.0, up=2.0e-5, N=64)
grid, ev, rec = build(cfg, "imag")
psi = ev.run(grid.gaussian().to(grid.device))

rho = torch.abs(psi)**2
V_trap = ev.potential(0.0)

K_direct = (torch.sum(0.5*grid.K2 * torch.abs(torch.fft.fftn(psi))**2)
            * grid.dV / grid.n_points).item()
V_direct = (torch.sum(V_trap * rho) * grid.dV).item()
I_direct = (0.5 * cfg.G0 * torch.sum(rho**2) * grid.dV).item()   # (G0/2)∫|psi|^4

print(f"norm     = {grid.unitless_norm(psi).item():.12f}")
print(f"K: direct={K_direct:.6f}  recorder={rec.energies()[-1][rec.columns.index('kinetic')]:.6f}")
print(f"V: direct={V_direct:.6f}  recorder={rec.energies()[-1][rec.columns.index('potential')]:.6f}")
print(f"I: direct={I_direct:.6f}  recorder={rec.energies()[-1][rec.columns.index('g0 (contact)')]:.6f}")
print(f"residual (direct) = {2*K_direct - 2*V_direct + 3*I_direct:+.6f}")

for dtau in (5e-3, 2.5e-3, 1.25e-3, 6.25e-4):
    cfg = small(include_g0=True, include_g2=False, a02=0.0, up=2.0e-5, N=64,
                imag_dtau=dtau, imag_max_steps=200_000)
    grid, ev, rec = build(cfg, "imag")
    ev.run(grid.gaussian().to(grid.device))
    e, c = rec.energies()[-1], rec.columns
    K, V, I = (e[c.index(n)] for n in ("kinetic", "potential", "g0 (contact)"))
    print(f"dtau={dtau:.2e}  K={K:.6f}  residual/V={abs(2*K-2*V+3*I)/V:.3e}")'''

def test_ground_state_cache_roundtrip_and_recovery(tmp_path):
    """The cache is pickle-free and atomic; an unreadable file is recomputed,
    not fatal (a Drive copy of a file still being written looks like this)."""
    import warnings
    from newsim.studies.common import ground_state
    cfg = small(include_g0=True, imag_max_steps=4000, tolerance=1e-8)
    grid = Grid(cfg, "cpu")
    cutoff = make_cutoff(cfg, grid)

    psi = ground_state(cfg, grid, cutoff, tmp_path, "cpu")
    path = storage.ground_state_path(cfg, root=tmp_path / "ground_states")
    assert path.exists() and not list(path.parent.glob("*.partial*"))
    again, meta = storage.load_ground_state(path, cfg, "cpu")
    assert torch.equal(again, psi) and meta["converged"]

    path.write_bytes(path.read_bytes()[:1000])          # truncate it
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        psi2 = ground_state(cfg, grid, cutoff, tmp_path, "cpu")
    assert any("recomputing" in str(x.message) for x in w)
    assert torch.allclose(psi2, psi)
    storage.load_ground_state(path, cfg, "cpu")         # rewritten and readable


def test_depletion_matches_known_limits():
    """s-wave limit (8/3 sqrt(pi)) sqrt(n a^3); leading order beta^2 Lam^3 /
    (480 pi^2 n) at small beta (the note, Eq. 8); unstable flagged above beta = 1."""
    from newsim.depletion import depletion, max_a02
    m, a0, n = 1.9e-25, 2e-9, 1.891e20
    d0 = depletion(n, a0, 0.0, m, 1e8)
    assert abs(d0["nex_over_n"] / d0["swave"] - 1) < 1e-3
    a02, Lam = 1.3e-24, 1e8
    d = depletion(n, a0, a02, m, Lam)
    lead = d["beta"]**2 * Lam**3 / (480 * math.pi**2 * n)
    assert abs((d["nex_over_n"] - d0["nex_over_n"]) / lead - 1) < 0.03
    assert not d["unstable"] and depletion(n, a0, 1e-22, m, 5e6)["unstable"]
    a = max_a02(n, a0, m, 1e8, 0.01)
    assert abs(depletion(n, a0, a, m, 1e8)["nex_over_n"] - 0.01) < 1e-4


def test_lattice_depth_modulation():
    """V(t) = (1 + A sin(w t)) V_lattice in real time; static in imaginary time;
    trap modulation on a lattice is refused rather than silently ignored."""
    cfg = small(up=4.2e-6, trap_kind="lattice", lattice_spacing=0.84e-6,
                lattice_depth=2.0, lattice_mod_amp=0.5, lattice_mod_freq=3.0)
    grid = Grid(cfg, "cpu")
    V0 = make_potential(cfg, grid, stage="imag")
    V = make_potential(cfg, grid, stage="real")
    assert V0.is_static and not V.is_static
    t = 0.37
    assert torch.allclose(V(t), V0(0) * (1 + 0.5 * math.sin(3.0 * t)))
    for bad in (dict(lattice_mod_amp=1.5), dict(modulation_amp=0.1, modulation_freq=1.0)):
        try:
            replace(cfg, **bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} was accepted")


def test_seed_noise_is_deterministic_and_band_limited():
    from newsim.studies.common import seed_noise, seeded, control_of
    cfg = small(include_g0=True, seed_amp=1e-3, seed_kmax=2e6, seed_rng=3, a02=1e-24)
    grid = Grid(cfg, "cpu")
    eta = seed_noise(cfg, grid)
    assert torch.equal(eta, seed_noise(control_of(cfg), grid))      # same noise in the control
    assert abs((torch.sum(torch.abs(eta)**2) * grid.dV).item() - 1e-6) < 1e-12
    eta_k = torch.fft.fftn(eta)
    assert torch.abs(eta_k[grid.K2.expand(grid.shape) > (2e6 * cfg.l)**2]).max() < 1e-12
    psi = seeded(cfg, grid, grid.gaussian())
    assert abs(grid.unitless_norm(psi).item() - 1) < 1e-12


def test_kspace_fractions_recorded():
    """A uniform periodic gas sits entirely at k = 0; the recorder sees it."""
    from newsim.studies.common import kspace_masks
    cfg = small(include_g0=True, trap_kind="none", up=4.2e-6, time_steps=20)
    grid, ev, _ = build(cfg)
    rec = Recorder([t.name for t in ev.terms], track_modes=False,
                   kspace_masks=kspace_masks(cfg, grid))
    ev.recorder = rec
    psi = torch.ones(grid.shape, dtype=grid.complex_dtype)
    psi = psi / torch.sqrt(grid.unitless_norm(psi))
    ev.run(psi)
    f = rec.kspace_fractions()
    assert f.shape[1] == 1 and np.allclose(f[:, 0], 1.0, atol=1e-12)


def test_g2_modulation():
    """a02(t) = a02 (1 + A sin(w t)) scales the g2 field in real time only; the
    control has no drive; a drive without g2, or A outside [0, 1], is refused."""
    from newsim.studies.common import control_of
    cfg = small(include_g0=True, include_g2=True, a02=1e-24, g2_mod_amp=0.5, g2_mod_freq=3.0)
    grid = Grid(cfg, "cpu")
    cut = make_cutoff(cfg, grid)
    psi = grid.gaussian()
    (_, g2_imag), (_, g2_real) = (make_terms(cfg, grid, cut, stage=s) for s in ("imag", "real"))
    assert g2_imag.is_static and not g2_real.is_static
    t = 0.37
    assert torch.allclose(g2_real.field(psi, t), g2_imag.field(psi) * (1 + 0.5 * math.sin(3.0 * t)))
    assert len(make_terms(control_of(cfg), grid, cut)) == 1
    for bad in (dict(g2_mod_amp=1.5), dict(a02=0.0), dict(g2_mod_freq=0.0)):
        try:
            replace(cfg, **bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} was accepted")


def test_up_z_and_absorber():
    """up_z stretches only the z axis; the absorbing layer is 1 inside, < 1 at the
    faces, only in real time, and leaves the old ground-state keys unchanged."""
    from newsim.potentials import absorber_mask
    cfg = small()
    assert replace(cfg, up_z=None).ground_state_key() == cfg.ground_state_key()
    long = replace(cfg, up_z=2 * cfg.up, Nz=2 * cfg.N)
    g = Grid(long, "cpu")
    assert abs(g.dz - g.dx) < 1e-12 and abs(g.z[0].item() + 2 * cfg.up) < 1e-15
    assert long.ground_state_key() != replace(long, up_z=None).ground_state_key()
    ab = replace(long, absorb_width=1e-6, absorb_width_z=2e-6, absorb_rate=50.0)
    assert absorber_mask(long, g, 0.01) is None
    mask = absorber_mask(ab, g, 0.01)
    N, nz = cfg.N, 2 * cfg.N
    assert mask[N // 2, N // 2, nz // 2] == 1.0          # centre untouched
    assert mask[0, N // 2, nz // 2] < 1.0 and mask[N // 2, N // 2, 0] < 1.0
    assert ab.ground_state_key() == long.ground_state_key()
    for bad in (dict(absorb_rate=0.0), dict(absorb_width=cfg.up)):
        try:
            replace(ab, **bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} was accepted")
