"""Every parameter, in one immutable, validated object."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, asdict, fields
from pathlib import Path
from .ramps import RAMP_KINDS

import scipy.constants as const

from .cutoff import CUTOFFS       # the registry IS the list of valid names

HBAR = const.hbar


@dataclass(frozen=True)
class SimulationConfig:
    # --- physical inputs (no defaults: you must state these) ---
    Np: float                      # particle number
    m: float                       # atomic mass, kg
    omega: float                   # trap frequency, rad/s
    a0: float                      # s-wave scattering length, m
    a02: float                     # scattering volume for the g2 term, m^3
    up: float                      # half box length, m
    N: int                         # grid points along x and y

    # --- geometry ---
    Nz: int | None = None          # grid points along z; None means "same as N"
    up_z: float | None = None      # half box length along z, m; None means "same as up"
    absorb_width: float = 0.0      # m: absorbing layer at the x and y faces (real time only; 0 = none)
    absorb_width_z: float | None = None  # m: at the z faces (None = absorb_width)
    absorb_rate: float = 0.0       # peak damping rate in the layer, units of omega
    sigma: float = 10e-6           # width of the Gaussian ansatz, m
    y_scale: float = 1.0
    z_scale: float = 1.0

    # --- trap ---
    gamma: float = 1.0             # z anisotropy, real time
    imag_gamma: float = 1.0        # z anisotropy, imaginary time
    modulation_amp: float = 0.0
    modulation_freq: float = 0.0

    # --- real-time evolution ---
    ev_time: float = 0.015
    time_steps: int = 10_000

    # --- imaginary-time evolution ---
    imag_dtau: float = 1e-4
    imag_max_steps: int = 10_000
    tolerance: float = 1e-6

    # --- numerics ---
    cutoff: str = "Hard Cutoff"
    cutoff_coeff: float = 0.9
    cutoff_kc: float | None = None        # optional override of kc, m^-1
    include_g0: bool = True
    include_g2: bool = True
    high_precision: bool = True

    # --- g2 ramp (real time only; the ground state is computed with g2 OFF) ---
    g2_ramp: str = "none"          # one of ramps.RAMP_KINDS
    g2_ramp_start: float = 0.0     # s, hold time before the ramp begins
    g2_ramp_time: float = 0.0      # s, duration (time constant for "exponential")
    a02_initial: float = 0.0       # m^3, a02 before the ramp (0 = g2 off)
    g2_mod_amp: float = 0.0        # a02(t) = a02 (1 + A sin(w t)), 0 <= A <= 1 (real time only)
    g2_mod_freq: float = 0.0       # w, units of omega

    # --- g0 quench/ramp (real time only; the ground state always uses full g0) ---
    g0_ramp: str = "none"          # one of ramps.RAMP_KINDS
    g0_ramp_start: float = 0.0     # s, when the quench/ramp happens
    g0_ramp_time: float = 0.0      # s, duration (0 for a quench)
    g0_final: float = 0.0          # fraction of g0 remaining afterwards

    gamma_mod_amp: float = 0.0     # modulates gamma itself: drives the l=2 mode
    gamma_mod_freq: float = 0.0    # unitless (units of omega); sqrt(2) is quadrupole resonance

    # --- run control ---
    init_type: str = "Ground State"
    plot_fraction: float = 1 # NOTE: at the moment this has no functionality. We are just saving frames when we measure energy. If we want distinct recording frequencies for energy and plotting, we can use this.
    track_waist: bool = False
    track_modes: bool = False

    # --- trap geometry: "harmonic" or "box" ---
    trap_kind: str = "harmonic"
    box_L_perp: float = 4.0        # box half-length in x, y (units of l)
    box_L_z: float = 4.0           # box half-length in z (units of l)
    box_height: float = 200.0      # wall height (hbar*omega)
    box_width: float = 0.0         # wall width (units of l); 0 = 2*dx
    box_squeeze: str = "none"      # ramp kind for shrinking the walls
    box_squeeze_start: float = 0.0 # s
    box_squeeze_time: float = 0.0  # s
    box_squeeze_to: float = 1.0    # final box size as a fraction of the initial

    # --- optical lattice (trap_kind="lattice"): V = s E_R sum sin^2(pi x_i / d) ---
    lattice_depth: float = 0.0     # s, in units of the recoil energy E_R
    lattice_spacing: float = 1e-6  # d, m (sites at x_i = n d; density modulated at 2 pi/d)
    lattice_axes: str = "z"        # which axes carry a lattice: "z", "x", "xz", "xyz", ...
    lattice_mod_amp: float = 0.0   # depth s(t) = s (1 + A sin(w t)), 0 <= A <= 1 (real time only)
    lattice_mod_freq: float = 0.0  # w, units of omega

    # --- seed for instabilities (added to psi_0 AFTER the ground state; real time only) ---
    seed_amp: float = 0.0          # rms of the added noise: its norm is seed_amp**2 of psi's
    seed_kmax: float | None = None # m^-1: noise only at |k| < seed_kmax (None = cutoff_kc)
    seed_rng: int = 0              # RNG seed, so a run and its control get the same noise
    kspace_band: tuple | None = None  # (kmin, kmax) m^-1: also record the share of atoms in
                                      # this |k| shell, all of it and the parts along / across z

    @property
    def nz(self) -> int:
        return self.N if self.Nz is None else self.Nz

    @property
    def l(self) -> float:
        """Harmonic-oscillator length: the natural unit of length (m)."""
        return math.sqrt(HBAR / (self.m * self.omega))

    @property
    def tau(self) -> float:
        return 1.0 / self.omega

    @property
    def g0(self) -> float:
        return 4 * math.pi * HBAR**2 * self.a0 * self.Np / self.m

    @property
    def g2(self) -> float:
        return 6 * math.sqrt(5) * math.pi * HBAR**2 * self.a02 * self.Np / self.m

    @property
    def G0(self) -> float:
        return self.g0 / (self.l**3 * HBAR * self.omega)

    @property
    def G2(self) -> float:
        return self.g2 / (self.l**5 * HBAR * self.omega)

    @property
    def dt(self) -> float:
        return self.ev_time / self.time_steps

    @property
    def dtau(self) -> float:
        return self.dt / self.tau

    @property
    def plot_every(self) -> int:
        """Whole number of steps between frames. Approximate by design (see Q3)."""
        return max(1, round(self.time_steps * self.plot_fraction))

    @property
    def half_z(self) -> float:
        """Half box length along z, m."""
        return self.up if self.up_z is None else self.up_z

    @property
    def unitless_up(self) -> float:
        """Half box length in units of the oscillator length."""
        return self.up / self.l

    @property
    def elastic_ratio(self) -> float:
        """The ratio of the g2 term to the g0 term, in oscillator units."""
        if self.G0 == 0:
            return float("inf")          # non-interacting: no interaction scale at all
        if self.G0 < 0:
            return float("nan")          # attractive: elastic ratio is not defined
        return self.G2 / self.G0

    @property #NOTE: I haven't incorporated this as a check. The function is just here for now. Maybe also add the unitless gas parameter.
    def collapse_parameter(self) -> float:
        """N|a0|/l. Attractive condensates collapse above ~0.5 (Bradley et al.).
        Meaningless for a0 > 0."""
        return self.Np * abs(self.a0) / self.l

    @property
    def tf_radius(self) -> float:
        """Thomas-Fermi radius estimate (m) in x and y: R/l = (15 G0 gamma / 4 pi)^(1/5),
        gamma = imag_gamma (the ground state's trap); along z it is R / gamma.
        Contact term only - an estimate for sizing the box."""
        return self.l * (15 * self.G0 * self.imag_gamma / (4 * math.pi))**0.2

    # ---------- validation: runs at construction, before anything is used ----------
    def __post_init__(self):
        bad = []

        for name in ("N", "time_steps", "imag_max_steps"):
            v = getattr(self, name)
            if not isinstance(v, int) or v <= 0:
                bad.append(f"{name} must be a positive int, got {v!r}")

        if self.up_z is not None and self.up_z <= 0:
            bad.append(f"up_z must be positive or None, got {self.up_z}")
        if self.up_z is not None and self.trap_kind == "lattice":
            bad.append("up_z is not supported with a lattice (the site count is checked on up)")
        wz = self.absorb_width if self.absorb_width_z is None else self.absorb_width_z
        if (self.absorb_width or wz) and self.absorb_rate <= 0:
            bad.append("an absorbing layer needs absorb_rate > 0")
        if not (0 <= self.absorb_width < self.up and 0 <= wz < self.half_z):
            bad.append("absorbing layers must be >= 0 and thinner than the half box")
        if (self.absorb_width or wz) and self.trap_kind in ("none", "lattice"):
            bad.append("an absorbing layer would eat a gas that fills the periodic cell")
        if self.Nz is not None and (not isinstance(self.Nz, int) or self.Nz <= 0):
            bad.append(f"Nz must be a positive int or None, got {self.Nz!r}")

        for name in ("Np", "m", "omega", "up", "sigma", "ev_time",
                     "imag_dtau", "tolerance"):
            v = getattr(self, name)
            if not isinstance(v, (int, float)) or v <= 0:     # int is fine!
                bad.append(f"{name} must be a positive number, got {v!r}")

        if self.cutoff not in CUTOFFS:
            bad.append(f"cutoff must be one of {sorted(CUTOFFS)}, got {self.cutoff!r}")

        if self.init_type not in ("Gaussian", "Ground State"):
            bad.append(f"init_type must be 'Gaussian' or 'Ground State', "
                       f"got {self.init_type!r}")

        if not 0.0 < self.plot_fraction <= 1.0:
            bad.append(f"plot_fraction must be in (0, 1], got {self.plot_fraction}")

        # physical sanity, now that l is computable
        if not 1e-9 < self.l < 1e-3:
            bad.append(f"oscillator length l = {self.l:.3e} m is outside "
                       f"any plausible range - check m and omega")
        if not 0.1 < self.sigma / self.l < 10:
            bad.append(f"sigma/l = {self.sigma/self.l:.2f}; the ansatz is not on "
                       f"the scale of the trap")

        if self.cutoff_kc is not None and self.cutoff_kc <= 0:
            bad.append(f"cutoff_k must be positive or None, got {self.cutoff_kc}")

        if self.g2_ramp not in RAMP_KINDS:
            bad.append(f"g2_ramp must be one of {RAMP_KINDS}, got {self.g2_ramp!r}")
        elif self.g2_ramp not in ("none", "quench") and self.g2_ramp_time <= 0:
            bad.append(f"g2_ramp={self.g2_ramp!r} needs g2_ramp_time > 0")
        if self.g2_ramp_start < 0:
            bad.append(f"g2_ramp_start must be >= 0, got {self.g2_ramp_start}")
        if self.g2_ramp != "none" and not (self.include_g2 and self.a02 != 0):
            bad.append("g2_ramp is set but the g2 term is off "
                       "(include_g2=False or a02=0) - there is nothing to ramp")
        if self.g2_ramp == "none" and self.a02_initial != 0.0:
            bad.append("a02_initial only has meaning with a g2 ramp")
        if self.g2_ramp != "none" and not (self.a02_initial * self.a02 >= 0
                                           and abs(self.a02_initial) < abs(self.a02)):
            bad.append(f"a02_initial must lie between 0 and a02 "
                       f"(got {self.a02_initial:g}, a02 = {self.a02:g})")

        if self.g0_ramp not in RAMP_KINDS:
            bad.append(f"g0_ramp must be one of {RAMP_KINDS}, got {self.g0_ramp!r}")
        elif self.g0_ramp not in ("none", "quench") and self.g0_ramp_time <= 0:
            bad.append(f"g0_ramp={self.g0_ramp!r} needs g0_ramp_time > 0")
        if not 0.0 <= self.g0_final <= 1.0:
            bad.append(f"g0_final must be in [0, 1], got {self.g0_final}")
        if self.g0_ramp != "none" and not self.include_g0:
            bad.append("g0_ramp is set but include_g0 is False - nothing to quench")

        if self.gamma_mod_amp < 0:
            bad.append(f"gamma_mod_amp must be >= 0, got {self.gamma_mod_amp}")
        if self.gamma_mod_amp != 0.0 and self.gamma_mod_freq <= 0:
            bad.append("gamma_mod_amp is set but gamma_mod_freq is not")

        if self.trap_kind not in ("harmonic", "box", "none", "lattice"):
            bad.append(f"trap_kind must be 'harmonic', 'box', 'none' or 'lattice', "
                       f"got {self.trap_kind!r}")
        if self.trap_kind == "lattice":
            if self.lattice_depth < 0:
                bad.append(f"lattice_depth must be >= 0, got {self.lattice_depth}")
            if self.lattice_spacing <= 0:
                bad.append(f"lattice_spacing must be positive, got {self.lattice_spacing}")
            elif not self.lattice_axes or set(self.lattice_axes) - set("xyz") \
                    or len(set(self.lattice_axes)) != len(self.lattice_axes):
                bad.append(f"lattice_axes must be distinct letters from 'xyz', "
                           f"got {self.lattice_axes!r}")
            else:
                sites = 2 * self.up / self.lattice_spacing
                if abs(sites - round(sites)) > 1e-6:
                    bad.append(f"the periodic box 2*up = {2*self.up:g} m holds "
                               f"{sites:.4f} lattice sites; it must be a whole number "
                               f"or the lattice has a seam at the boundary")
        if self.trap_kind != "harmonic" and (self.modulation_amp or self.gamma_mod_amp):
            bad.append("modulation_amp / gamma_mod_amp only act on a harmonic trap; "
                       "for a lattice use lattice_mod_amp")
        if not 0.0 <= self.lattice_mod_amp <= 1.0:
            bad.append(f"lattice_mod_amp must be in [0, 1] (the depth cannot go "
                       f"negative), got {self.lattice_mod_amp}")
        if self.lattice_mod_amp and (self.trap_kind != "lattice" or self.lattice_mod_freq <= 0):
            bad.append("lattice_mod_amp needs trap_kind='lattice' and lattice_mod_freq > 0")
        if not 0.0 <= self.g2_mod_amp <= 1.0:
            bad.append(f"g2_mod_amp must be in [0, 1] (a02 keeps its sign), "
                       f"got {self.g2_mod_amp}")
        if self.g2_mod_amp and (self.g2_mod_freq <= 0 or not (self.include_g2 and self.a02 != 0)):
            bad.append("g2_mod_amp needs g2_mod_freq > 0 and the g2 term on (a02 != 0)")
        if self.kspace_band is not None and not (len(self.kspace_band) == 2
                                                 and 0 < self.kspace_band[0] < self.kspace_band[1]):
            bad.append(f"kspace_band must be (kmin, kmax) with 0 < kmin < kmax, got {self.kspace_band}")
        if self.seed_amp < 0:
            bad.append(f"seed_amp must be >= 0, got {self.seed_amp}")
        if self.seed_kmax is not None and self.seed_kmax <= 0:
            bad.append(f"seed_kmax must be positive or None, got {self.seed_kmax}")
        if self.trap_kind == "box":
            for nm in ("box_L_perp", "box_L_z", "box_height"):
                if getattr(self, nm) <= 0:
                    bad.append(f"{nm} must be positive")
            if self.box_squeeze not in RAMP_KINDS:
                bad.append(f"box_squeeze must be one of {RAMP_KINDS}")
            if not 0 < self.box_squeeze_to <= 1:
                bad.append(f"box_squeeze_to must be in (0, 1], got {self.box_squeeze_to}")



        if bad:
            raise ValueError("Invalid SimulationConfig:\n  - " + "\n  - ".join(bad))

    # ---------- identity ----------
    GROUND_STATE_FIELDS = (          # no annotation => a class attr, NOT a field
        "Np", "m", "omega", "a0", "a02", "up", "sigma", "y_scale", "z_scale",
        "imag_gamma", "include_g0", "include_g2", "high_precision",
        "cutoff", "cutoff_coeff", "imag_dtau", "tolerance", "cutoff_kc"
    )

    def ground_state_key(self) -> str:
        """A short hash of everything the ground state depends on."""
        payload = {k: getattr(self, k) for k in self.GROUND_STATE_FIELDS}
        payload["N"]  = self.N
        payload["nz"] = self.nz          # RESOLVED, not the Nz shorthand
        if self.up_z is not None:        # only when set, so existing cache keys are unchanged
            payload["up_z"] = self.up_z
        if self.trap_kind != "harmonic":
            payload["box"] = (self.trap_kind, self.box_L_perp, self.box_L_z,
                              self.box_height, self.box_width)
        if self.trap_kind == "lattice":
            payload["lattice"] = (self.lattice_depth, self.lattice_spacing,
                                  self.lattice_axes)
        if self.g2_ramp != "none":
            payload["a02_ground_state"] = self.a02_initial
        blob = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def to_dict(self) -> dict:
        """Everything, for writing beside a run. Derived values included."""
        d = asdict(self)
        d["_derived"] = {k: getattr(self, k) for k in
                         ("nz", "l", "tau", "g0", "g2", "G0", "G2","elastic_ratio",
                          "dt", "dtau", "plot_every", "unitless_up" )}
        return d

    def summary(self) -> str:
        """A readable report of the configuration and what it implies.

        Grouped, with units and the derived quantities placed next to the
        inputs they come from. Print this at the top of every run.
        """
        d = self.to_dict()
        w = 22   # label column width

        def row(label, value, unit="", note=""):
            v = f"{value:.6g}" if isinstance(value, float) else str(value)
            line = f"  {label:<{w}} {v:>14} {unit:<8}"
            return f"{line} {note}".rstrip()

        L = []
        L.append("=" * 72)
        L.append("SimulationConfig")
        L.append("=" * 72)

        L.append("\nPhysical")
        L.append(row("particle number", self.Np))
        L.append(row("atomic mass", self.m, "kg"))
        L.append(row("trap frequency", self.omega / (2 * math.pi), "Hz",
                        f"(omega = {self.omega:.4g} rad/s)"))
        L.append(row("scattering length", self.a0 * 1e9, "nm"))
        L.append(row("scattering volume", self.a02, "m^3"))

        L.append("\nScales")
        L.append(row("oscillator length l", self.l * 1e6, "um"))
        L.append(row("time unit 1/omega", self.tau * 1e3, "ms",
                     f"(trap period {2 * math.pi * self.tau * 1e3:.4g} ms)"))
        L.append(row("G0", self.G0, "", "contact, unitless"))
        L.append(row("G2", self.G2, "", "quadrupole, unitless"))

        L.append("\nGrid")
        L.append(row("points (N, N, nz)", f"{self.N} x {self.N} x {self.nz}"))
        L.append(row("half box", self.up * 1e6, "um",
                        f"= {self.up / self.l:.2f} l"))
        if self.up_z is not None:
            L.append(row("half box along z", self.up_z * 1e6, "um",
                         f"= {self.up_z / self.l:.2f} l, dz = {2*self.up_z/self.nz/self.l:.3f} l"))
        dx = 2 * self.up / self.N / self.l
        L.append(row("spacing dx", dx, "l",
                        "OK" if dx < 0.5 else "COARSE - resolves poorly"))
        L.append(row("ansatz sigma", self.sigma * 1e6, "um",
                        f"= {self.sigma / self.l:.2f} l"))

        L.append("\nReal time")
        L.append(row("duration", self.ev_time * 1e3, "ms"))
        L.append(row("steps", self.time_steps))
        L.append(row("dt", self.dt * 1e6, "us", f"= {self.dtau:.4g} tau"))
        L.append(row("z anisotropy gamma", self.gamma))
        if self.trap_kind != "harmonic":
            L.append(row("trap", self.trap_kind))
        if self.trap_kind == "lattice":
            E_R = 0.5 * (math.pi * self.l / self.lattice_spacing)**2
            L.append(row("lattice", f"{self.lattice_axes}", "",
                         f"d = {self.lattice_spacing*1e6:.4g} um, s = {self.lattice_depth:g} E_R, "
                         f"E_R = {E_R:.3g} hbar*omega, "
                         f"{2*self.up/self.lattice_spacing:.0f} sites"))
            if self.lattice_mod_amp:
                L.append(row("lattice depth drive", self.lattice_mod_amp, "",
                             f"s(t) = s (1 + A sin(w t)), w = {self.lattice_mod_freq:.4g} omega"))
        if self.absorb_rate:
            wz = self.absorb_width if self.absorb_width_z is None else self.absorb_width_z
            L.append(row("absorbing layer", self.absorb_rate, "omega",
                         f"widths {self.absorb_width*1e6:g} um (x, y), {wz*1e6:g} um (z)"))
        if self.seed_amp:
            L.append(row("seed noise", self.seed_amp, "",
                         f"rms, |k| < {self.seed_kmax or self.cutoff_kc or 0:.3g} m^-1, "
                         f"rng {self.seed_rng}"))
        if self.modulation_amp:
            L.append(row("modulation", self.modulation_amp, "",
                            f"at {self.modulation_freq:.4g} (unitless)"))
        elif self.trap_kind == "harmonic" and not self.gamma_mod_amp:
            L.append(row("modulation", "off", "", "-> static trap, V built once"))

        L.append("\nImaginary time")
        L.append(row("dtau", self.imag_dtau))
        L.append(row("max steps", self.imag_max_steps))
        L.append(row("tolerance", self.tolerance))
        L.append(row("z anisotropy", self.imag_gamma))

        L.append("\nNumerics")
        terms = [n for n, on in (("g0", self.include_g0),
                                    ("g2", self.include_g2 and self.a02 != 0)) if on]
        L.append(row("interactions", ", ".join(terms) or "none"))
        if self.g2_ramp == "none":
            L.append(row("g2 ramp", "none", "", "g2 on from t = 0"))
        else:
            L.append(row("g2 ramp", self.g2_ramp, "",
                         f"a02 {self.a02_initial:.3g} -> {self.a02:.3g} m^3, "
                         f"start {self.g2_ramp_start * 1e3:.3g} ms, "
                         f"duration {self.g2_ramp_time * 1e3:.3g} ms"))
        if self.g2_mod_amp:
            L.append(row("g2 drive", self.g2_mod_amp, "",
                         f"a02(t) = a02 (1 + A sin(w t)), w = {self.g2_mod_freq:.4g} omega"))
        if self.g0_ramp != "none":
            L.append(row("g0 quench", self.g0_ramp, "",
                         f"1 -> {self.g0_final:g} at {self.g0_ramp_start * 1e3:g} ms"))
        L.append(row("precision", "float64" if self.high_precision else "float32"))
        if self.cutoff_kc is not None:
            L.append(row("cutoff", self.cutoff, "",
                         f"k_c = {self.cutoff_kc:.3g} m^-1 = {self.cutoff_kc * self.l:.3g} / l"))
        else:
            L.append(row("cutoff", self.cutoff, "",
                         f"{self.cutoff_coeff} x Nyquist (moves with N!)"))

        L.append("\nRecording")
        L.append(row("waist", "on" if self.track_waist else "off"))
        L.append(row("modes", "on" if self.track_modes else "off"))

        L.append("\n" + "=" * 72)
        L.append(f"  cache key: {self.ground_state_key()}")
        L.append("=" * 72)
        return "\n".join(L)

    def print_summary(self):
        print(self.summary())


def parameters_markdown(cfg) -> str:
    """A Markdown table of every field and every derived quantity.

    Generated from the dataclass, so it cannot drift out of date. Regenerate
    after any change to SimulationConfig.
    """
    d = cfg.to_dict()
    derived = d.pop("_derived")

    # field -> the comment you wrote beside it isn't accessible at runtime,
    # so keep descriptions here, keyed by name. Missing keys render blank.
    DESCRIPTIONS = {
        "Np":     "particle number",
        "m":      "atomic mass (kg)",
        "omega":  "trap frequency (rad/s)",
        "a0":     "s-wave scattering length (m)",
        "a02":    "scattering volume for the g2 term (m^3)",
        "up":     "half box length (m)",
        "N":      "grid points along x and y",
        "Nz":     "grid points along z; None means same as N",
        "up_z":   "half box length along z (m); None means same as up",
        "sigma" : "width of the Gaussian ansatz (m)",
        "y_scale": "scale factor for y axis",
        "z_scale": "scale factor for z axis",
        "ev_time": "real-time evolution duration (s)",
        "time_steps": "real-time evolution steps",
        "imag_dtau": "imaginary-time evolution step size (s)",
        "imag_max_steps": "imaginary-time evolution max steps",
        "tolerance": "imaginary-time convergence tolerance",
        "cutoff": "type of cutoff function",
        "cutoff_coeff": "fraction of max k at which cutoff is applied",
        "include_g0": "boolean flag to include the g0 term in the Hamiltonian",
        "include_g2": "boolean flag to include the g2 term in the Hamiltonian",
        "gamma":  "z anisotropy of harmonic trap potential, gamma^2*omega^2*z in potential, real time",
        "imag_gamma": "z anisotropy of harmonic trap potential, gamma^2*omega^2*z in potential, imaginary time",
        "modulation_amp": "amplitude of trap modulation with driven harmonic trap potential",
        "modulation_freq": "frequency of trap modulation with driven harmonic trap potential",
        "high_precision": "boolean flag to use high-precision numerics",
        "init_type": "initial state type: Gaussian or Ground State",
        "plot_fraction": "fraction of steps to plot",
        "track_waist": "boolean flag to track the waist of the wavefunction",
        "track_modes": "boolean flag to track the modes of the wavefunction",
        "elastic_ratio": "ratio of the g2 term to the g0 term, in oscillator units",
        # ... fill in as you go
    }

    lines = ["<!-- GENERATED by parameters_markdown(). Do not edit by hand. -->",
             "", "## Inputs", "",
             "| Parameter | Value | Description |", "|---|---|---|"]
    for f in fields(cfg):
        v = d[f.name]
        lines.append(f"| `{f.name}` | `{v!r}` | {DESCRIPTIONS.get(f.name, '')} |")

    lines += ["", "## Derived", "",
              "| Quantity | Value |", "|---|---|"]
    for k, v in derived.items():
        val = f"{v:.6g}" if isinstance(v, float) else repr(v)
        lines.append(f"| `{k}` | `{val}` |")

    return "\n".join(lines) + "\n"


def write_parameters(cfg, path="PARAMETERS.md"):
    Path(path).write_text(parameters_markdown(cfg))
    return path