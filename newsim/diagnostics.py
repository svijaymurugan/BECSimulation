"""Measurement. Everything accumulates on the GPU; one transfer at the end."""
from __future__ import annotations

import warnings
import numpy as np
import torch


class Recorder:
    """Collects per-step diagnostics without stalling the GPU.

    Your original did `[e.real.item() for e in energy_tuple]` every step. Each
    .item() blocks the CPU until the entire GPU queue drains - five stalls per
    step, 50,000 over a run. Keeping the tensors on the device and stacking
    once at the end costs 560 kB of VRAM and zero stalls.

    You already solved this problem for the mode amplitudes (line 604 stacks
    them at the end). This applies the same fix to the energies.
    """

    def __init__(self, term_names, measure_every=1, frame_stride=10, dt=None, track_modes=False, track_waist=False, grid=None, track_frames=True, probe_indices=None, kspace_masks=None):
        self.columns = ["kinetic", "potential", *term_names, "total"]
        self.track_modes = track_modes
        self.measure_every, self.track_frames = measure_every, track_frames
        self.dt = dt
        self._rows = []
        self._frames_xy, self._frames_xz = [], []
        self.frame_stride = frame_stride
        self._frame_calls = 0
        self._kx, self._kz = [], []
        # {name: 0/1 float tensor on the grid}: the fraction of |psi_k|^2 inside
        # each mask, every measurement (e.g. the condensate fraction at k = 0)
        self.kspace_masks = dict(kspace_masks or {})
        self._kfrac = []
        self._knorm = []
        self._waist = []
        self.track_waist = track_waist
        self._grid = grid
        self.probe_indices = list(probe_indices) if probe_indices else []
        self._probe = []

    @classmethod
    def energies_only(cls, term_names, **kwargs):
        """Energies and nothing else - the right Recorder for imaginary time."""
        return cls(term_names, track_modes=False, track_frames=False,
                   track_waist=False, **kwargs)

    def record_energies(self, energies):
        self._rows.append(
            torch.stack([energies[c] for c in self.columns]).detach())

    def record_modes(self, psi_k):
        if not self.track_modes:
            return
        self._kx.append(torch.fft.fftshift(torch.abs(psi_k[:, 0, 0])).detach())
        self._kz.append(torch.fft.fftshift(torch.abs(psi_k[0, 0, :])).detach())

    def record_kspace(self, psi_k):
        if not self.kspace_masks:
            return
        p = torch.abs(psi_k)**2
        tot = p.sum()
        self._knorm.append(tot.detach())
        self._kfrac.append(torch.stack([(p * m).sum() / tot
                                        for m in self.kspace_masks.values()]).detach())

    def kspace_fractions(self):
        if not self._kfrac:
            return None
        return torch.stack(self._kfrac).cpu().numpy()

    def relative_norms(self):
        """Norm at each k-space sample relative to the first (1 unless atoms are absorbed)."""
        if not self._knorm:
            return None
        n = torch.stack(self._knorm).cpu().numpy()
        return n / n[0]

    def record_waist(self, psi):
        if not self.track_waist:
            return
        self._waist.append(self._grid.second_moments(psi).detach())

    # ---- readers: these DO transfer, and are called once, at the end ----
    def last_total(self) -> float:
        """The only per-step transfer, and only imaginary time asks for it."""
        return self._rows[-1][-1].item()

    def energies(self):
        return torch.stack(self._rows).cpu().numpy()

    def modes(self):
        if not self._kx:
            return None, None
        return (torch.stack(self._kx).cpu().numpy(),
                torch.stack(self._kz).cpu().numpy())

    def waist(self):
        if not self._waist:
            return None
        return torch.stack(self._waist).cpu().numpy()

    def times(self):
        """Physical time for each recorded row. Never reconstruct this by hand."""
        if self.dt is None:
            raise ValueError("Recorder was built without dt; cannot give times.")
        return np.arange(len(self._rows)) * self.dt * self.measure_every

    # Recorder
    def record_frames(self, psi):
        if not self.track_frames:
            return
        k, self._frame_calls = self._frame_calls, self._frame_calls + 1
        if k % self.frame_stride:
            return
        rho = torch.abs(psi)**2
        self._frames_xy.append(torch.sum(rho, dim=2).to(torch.float32).detach())
        self._frames_xz.append(torch.sum(rho, dim=1).to(torch.float32).detach())

    def frame_times(self):
        """Physical time of each saved frame. Frames are every frame_stride-th
        measurement, so they coincide with rows of times()."""
        return (np.arange(len(self._frames_xy))
                * self.dt * self.measure_every * self.frame_stride)    

    def frames(self):
        if not self._frames_xy:
            return None, None
        return (torch.stack(self._frames_xy).cpu().numpy(),
                torch.stack(self._frames_xz).cpu().numpy())

    def record_probe(self, psi_k):
        """Complex psi_k at a few chosen modes. Phases are the whole point:
        a frequency shift of 1e-5 is invisible in |psi_k| but shows up as a
        phase difference growing linearly in time."""
        if not self.probe_indices:
            return
        self._probe.append(torch.stack(
            [psi_k[i, j, k] for (i, j, k) in self.probe_indices]).detach())
    def probes(self):
        return torch.stack(self._probe).cpu().numpy() if self._probe else None

class NormMonitor:
    """Real-time evolution is unitary. Warn if it stops being so."""

    def __init__(self, grid, every=100, tol=1e-8):
        self.grid, self.every, self.tol = grid, every, tol

    def check(self, psi, i, evolution):
        if i % self.every:
            return
        n = self.grid.unitless_norm(psi).item()
        if abs(n - 1.0) > self.tol:
            warnings.warn(f"norm drifted to {n:.12f} at step {i}", RuntimeWarning)


class EnergyMonitor:
    """With a time-independent Hamiltonian, total energy should be constant.

    Goes silent when the trap is modulated or any coupling is ramped - energy
    is not expected to be conserved then, and warning would be noise.
    """

    def __init__(self, every=500, rel_tol=1e-4):
        self.every, self.rel_tol = every, rel_tol
        self._reference = None

    def check(self, psi, i, evolution):
        if not evolution.is_static or i % self.every:
            return
        e = evolution.recorder.last_total()
        if self._reference is None:
            self._reference = e
            return
        drift = abs(e - self._reference) / abs(self._reference)
        if drift > self.rel_tol:
            warnings.warn(f"energy drifted {drift:.2e} by step {i} "
                          f"- consider a smaller dt", RuntimeWarning)