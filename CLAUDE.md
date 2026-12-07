# newsim — GPE simulation of an elastic (quadrupole) BEC

Split-step Fourier integration of the Gross–Pitaevskii equation with a contact
term and an anisotropic "elastic" quadrupole term, in PyTorch.

## Where things run

| work | where | why |
|---|---|---|
| editing the package, tests, review | here (CPU) | tests use tiny grids; no CUDA needed |
| analysis of stored runs | here (CPU) | `.npz` files hold 2-D frames; pure numpy |
| ITE + real-time evolution | Colab T4 | N=192³ float64; minutes to hours |

Never add a GPU-only dependency to the import path of `config`, `grid`,
`storage` or `plotting` — analysis must import cleanly on a CPU-only machine.

Studies live in `newsim/studies/` as importable modules with a `main()`. A study
defines `RUNS = {label: SimulationConfig}` and calls `studies.common.run_study`,
which pairs every run with an a02 = 0 control from the same ground state and
writes `<out>/<study>/<label>/{g2,ctl}/run.npz` plus `<label>/gifs/*.gif`
(density GIFs per run, and a (g2 − control) difference GIF). Ground states are
cached in `<out>/ground_states/`. Finished pairs are skipped, so runs resume.
`run_study(..., separate_ground_states=True)` starts each run from its own
ground state (g2 on / off) instead of quenching g2 — use it when beta < 1 and a
quench transient would be as large as the g2 effect. `seed_amp` adds the same
band-limited noise to both runs' psi_0 (a stand-in for quantum fluctuations,
so an instability needs ~12 e-folds, not ~35 from round-off).
`g2_mod_amp`/`g2_mod_freq` drive a02(t) = a02 (1 + A sin(w t)) in real time
(ITE and the control see no drive). At beta < 1 this is the one drive whose
instability exists only because of g2: Mathieu pumping at W = 2 w_B(k), rate
eps^2 A beta |P2| / (4 w_B), fastest for k || z (`studies/g2_modulated.py`).
In a trap the pumped waves (v_g ~ k) leave the cloud: measured growth ~
Gamma - v_g/R, so the cloud must be long along z (`g2_modulated_trap.py`: a
cigar, R_z = 50 um). That study uses `up_z`/`Nz` (a longer box along z) and an
absorbing layer (`absorb_width[_z]`, `absorb_rate`; real time only) so a
periodic box does not send escaping waves back in; `norms` in run.npz records
the norm it removes.
The package uses relative imports; install with `pip install -e .` (the old
notebooks that `%cd newsim` and import flat modules no longer work).
Notebooks are thin drivers that clone the repo and call `main()`; they must
contain no physics and no analysis logic. If a notebook starts accumulating
functions, move them into the package.

## Units and conventions

Lengths in the oscillator length `l = sqrt(hbar/(m*omega))`, energies in
`hbar*omega`, time in units of `1/omega` (`cfg.tau = 1/omega`, NOT the trap
period `2*pi/omega`; `dtau`, ramp times and `modulation_freq` all use it, so a
drive at `modulation_freq = sqrt(5)` is at `sqrt(5)*omega`). `G0` and `G2` are the
unitless couplings on `cfg`. Density `rho` is unitless; the wavefunction is
normalised so `integral |psi|^2 dV = 1` in unitless volume.

The quadrupole kernel is `(k^2/3 - k_z^2) = -k^2 * P` with
`P = cos^2(theta) - 1/3`, so `P` runs from `-1/3` (k perpendicular to z) to
`+2/3` (k parallel to z). **The most unstable direction is always k ∥ z.**

Useful closed forms (derived and checked against simulation):

```
mu       = 0.5 * (tf_radius / l)**2         # TF chemical potential
rho_peak = mu / G0
xi       = 1 / sqrt(2 * G0 * rho)           # healing length
chi      = 4 * rho * G2                     # instability parameter
```

- The depletion note writes this as `beta = 16 sqrt(5) pi n a02 = (2/3) chi`
  (n in m^-3). `newsim/depletion.py` evaluates its Bogoliubov depletion
  `n_ex/n` with `Lam = 1/r0`, the PHYSICAL range (r0 ~ 1-10 nm), not the
  simulation cutoff; the GPE has no quantum depletion, so this is an analytic
  check of its premise. Target: `n_ex/n < 0.01` with r0 = 10 nm, which forces
  beta < ~0.1 at our densities — so a valid-depletion run cannot be
  spontaneously unstable; instabilities there must be driven (parametric).
  It is undefined for beta > 1 (unstable modes have no stationary occupation).
- Instability requires `chi > 3/2`. This threshold is independent of `g0` and
  of `k`.
- Above threshold the unstable band is `k_on < k < k_c` with
  `k_on^2 = 6 * rho * G0 / (chi - 3/2)`. `k_on` does not depend on the cutoff.
- The growth rate `Gamma(k) = sqrt((k^2/2) * (|C| k^2 - 2 rho G0))`,
  `C = 1/2 - (4/3) rho G2`, is **monotonically increasing with no maximum**.
  The k^2 kernel has no ultraviolet scale, so the fastest-growing mode always
  sits at the cutoff. Any pattern scale must come from the cutoff or from
  nonlinear saturation. This is a property of the model, not a bug.

## Invariants — regressions that have already cost days

Each of these was a real bug found the hard way. There is a test for most of
them; if you touch the relevant code, run the tests.

1. **Kinetic energy is measured at the top of `step()`**, from the *unkicked*
   psi, with its own FFT. Measuring after `exp_V` makes the global error
   O(dtau) instead of O(dtau^2) and puts a ~0.7% deficit in K. The extra FFT is
   not optional.
2. **`t` must be passed to `term.field(psi, t)` on the propagation path**, not
   only on the measurement path. Omitting it evolves with the initial coupling
   while reporting the ramped one. Symptom: `E_g2` scales exactly with `G2`
   while the density is unchanged.
3. **Never reuse a `Recorder` across two `run()` calls.** Build it in the same
   cell/function as the run. Reuse silently concatenates and doubles plots.
4. **Store the waist in float64.** float32 quantises the aspect ratio at
   `1 - 2^-24 ~ 6e-8`, which is the same order as the signal being measured.
5. **Energy conservation only holds for a static Hamiltonian.** `EnergyMonitor`
   must return early when `not evolution.is_static`.
6. Imaginary time does not conserve energy or norm; only check those in RTE.
7. **The ground-state search must use `stage="imag"`** for both
   `make_terms` and `make_potential`. That drops ramps/quenches and every trap
   drive (modulation, gamma modulation, box squeeze) — none of which is in the
   ground-state cache key. Passing real-time terms or the real-time potential
   to ITE runs the drive against imaginary time.
8. **Time-dependent steps use V(t) for the first half-kick and V(t+dtau) for
   the second** (fields likewise). With V(t) in both halves a modulated run is
   O(dtau); measured error ratio 2.0 vs 4.0 per halving. Test:
   `test_time_dependent_step_is_second_order`.

## Analysis invariants

9. **Radially averaged structure factors must SUM per bin, not average.** A bin
   at radius `k` holds `~k` pixels, so `.mean()` dilutes a sharp peak by `1/k`
   while leaving the cloud-envelope peak at `k~1` intact — and dilutes harder
   on finer grids, so it manufactures fake grid-dependence. For stripe
   patterns prefer a 1-D profile along z with the envelope subtracted
   (Gaussian-smoothed) rather than cut away with a low-k threshold.
10. **Mode amplitudes need the global phase removed**: use
   `conj(psi_0)*psi_k + psi_0*conj(psi_-k)`, not `psi_k + conj(psi_-k)`.
   The naive form beats at `mu ± omega` and returns `G0*rho` as a spurious
   "mode". Runs with `mu = 0` will look fine and hide this.
11. **Growth-rate fits need an adaptive window** — between ~3x the seed
   amplitude and ~10% of the maximum. A fixed window lands past saturation.
   Also exclude the quench transient: a cutoff-independent onset time across a
   wide range of predicted rates means you are fitting the transient, not the
   instability.
12. **Golden-master comparisons need a scale-aware `atol`.** With `atol=0` a
    relative difference divides by near-zero elements (1e-20) and reports 100%.

## Method

- **Vary a parameter and read the exponent.** dtau-scaling separates an O(dtau)
  bug from O(dtau^2) truncation; threshold sweeps separate exponentials from
  power laws. This has resolved every ambiguous result so far.
- **Paired control runs** (identical config except `a02=0`) are how to measure a
  1e-5 effect against a 1e-10 floor.
- **Check grid convergence by re-running at finer N** before believing any
  claim about a length scale — but confirm the *estimator* is grid-independent
  first (see invariant 9).
- Energy drift in a static-H run is the resolution figure. Above ~1e-3 the
  pattern has outgrown the grid. Nyquist = 3x the cutoff is **not** enough
  margin for a saturated state, which generates harmonics.
- State what was measured versus what was inferred. Do not report a scaling law
  that was not tested.

## Colab notes

- `run_study.ipynb` is the driver: set `STUDY` (and optionally `ONLY`), run all.
  It installs the repo with `pip install --no-deps -e` so Colab's torch is untouched.
  Work must be pushed to GitHub (`main`) before Colab sees it.
- Pin `torch==2.5.1` with the cu121 index. Newer wheels (2.11+cu130) replace
  Colab's CUDA build and fail with `libnvrtc-builtins.so.13.0`.
- `@torch.compile` has caused apparent hangs on the first step. Leave it off
  unless benchmarking it specifically.
- Peak memory is ~15 complex arrays, not 8. N=320 is the practical float64
  limit on a T4.

## Commands

```bash
pip install -e .                                  # once, into .venv
pytest -q                                         # from the repo root; CPU, ~100 s
python -m newsim.studies.<name> --dry-run         # configs, predictions, T4 cost
python -m newsim.studies.<name> --smoke --out DIR # N=32, 60 steps: tests the pipeline on CPU
python -m newsim.studies.<name> --only LABEL ...  # a subset of runs
```
