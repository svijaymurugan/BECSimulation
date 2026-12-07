"""Bytes on disk. Every file describes itself."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

FORMAT_VERSION = 1


# ---------------- ground-state cache ----------------
#
# Stored as a plain .npz (no pickle), so a cache file does not depend on the
# torch version that wrote it, and written atomically (temp file, then rename),
# so a session that dies mid-write - or a Drive copy still syncing - never
# leaves a half-written file under the real name.

FORMAT_VERSION_GS = 2


def _atomic_savez(path, compressed=False, **arrays):
    path = Path(path)
    tmp = path.with_name(path.stem + ".partial.npz")
    (np.savez_compressed if compressed else np.savez)(tmp, **arrays)
    tmp.replace(path)


def ground_state_path(cfg, root="storage") -> Path:
    """Short, unique, and meaningless to a human - which is fine, because the
    file carries its own description inside."""
    return Path(root) / f"ground_state_{cfg.ground_state_key()}.npz"


def save_ground_state(path, psi, cfg, *, converged, final_energy, steps):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "format_version": FORMAT_VERSION_GS,
        "config":         cfg.to_dict(),
        "config_key":     cfg.ground_state_key(),
        "converged":      bool(converged),
        "final_energy":   float(final_energy),
        "steps":          int(steps),
        "created":        datetime.now().isoformat(timespec="seconds"),
    }
    _atomic_savez(path, psi=psi.detach().cpu().numpy(),
                  meta_json=np.array(json.dumps(meta, default=str)))


def load_ground_state(path, cfg, device, *, require_converged=True):
    """Load and VERIFY. A filename is a hint; the payload is the truth."""
    with np.load(path, allow_pickle=False) as data:
        payload = json.loads(str(data["meta_json"]))
        psi = torch.from_numpy(data["psi"].copy())

    if payload.get("config_key") != cfg.ground_state_key():
        raise ValueError(
            f"{path} was computed for a different configuration.\n"
            f"  file:   {payload.get('config_key')}\n"
            f"  wanted: {cfg.ground_state_key()}\n"
            f"Delete it or change your parameters back.")

    if require_converged and not payload.get("converged", False):
        raise ValueError(
            f"{path} holds a ground state that never converged "
            f"({payload.get('steps')} steps, E = {payload.get('final_energy')}). "
            f"Delete it and rerun with a larger imag_max_steps.")

    payload["psi"] = psi
    return psi.to(device), payload


# ---------------- run output ----------------


def run_directory(root="storage", label=None, cfg=None) -> Path:
    """A fresh, non-colliding output directory.

    Timestamp first so directories sort chronologically; optional human label;
    optional 8-char config hash so you can see at a glance whether two runs
    used the same physics. Example:
        storage/20260917_143022_gamma_1.20_a3f9c21b/

    Note the contrast with ground_state_path(), where collision is the POINT -
    identical physics should reuse one cached file. Here, a repeat run is data
    you want to keep.
    """
    parts = [datetime.now().strftime("%Y%m%d_%H%M%S")]
    if label:
        parts.append(label)
    if cfg is not None:
        parts.append(cfg.ground_state_key()[:8])
    return Path(root) / "_".join(parts)


def save_run(directory, cfg, grid, recorder, *, description="",
             psi_initial=None, psi_final=None, extras=None, overwrite=False):
    """Write the numbers. Plots are derived from these later, not instead.

    The file is self-describing: it carries the config, the time axis, and all
    four coordinate axes, so re-plotting months later needs no config object,
    no Grid and no GPU.

    Sizes at N=256, 10,000 steps, for calibration:
      energies + waist + modes   ~42 MB   <- always worth it
      one 2-D density frame f32  0.26 MB  <- cheaper than its own PNG
      one full 3-D psi c128       268 MB  <- checkpoints only
    """
    directory = Path(directory)
    path = directory / "run.npz"
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"{path} already exists. Pass overwrite=True to replace it, or use "
            f"storage.run_directory() for a timestamped directory.")
    directory.mkdir(parents=True, exist_ok=True)

    arrays = {
        "format_version": np.array(FORMAT_VERSION),
        "config_json":    np.array(json.dumps(cfg.to_dict(), default=str)),
        "description":    np.array(description),
        "created":        np.array(datetime.now().isoformat(timespec="seconds")),
        "columns":        np.array(recorder.columns),
        "times":          recorder.times(),
        "energies":       recorder.energies(),
        # --- axes: always written, so the file needs no Grid to re-plot ---
        "x_axis":  (grid.x / cfg.l).cpu().numpy(),
        "z_axis":  (grid.z / cfg.l).cpu().numpy(),
        "kx_axis": torch.fft.fftshift(grid.kx3.flatten()).cpu().numpy(),
        "kz_axis": torch.fft.fftshift(grid.kz3.flatten()).cpu().numpy(),
    }

    kx, kz = recorder.modes()
    if kx is not None:
        arrays["kx_amplitudes"] = kx.astype(np.float32)
        arrays["kz_amplitudes"] = kz.astype(np.float32)

    waist = recorder.waist()
    if waist is not None:
        arrays["waist"] = waist

    fxy, fxz = recorder.frames()
    if fxy is not None:
        arrays["frames_xy"] = fxy.astype(np.float32)
        arrays["frames_xz"] = fxz.astype(np.float32)
        arrays['frame_times'] = recorder.frame_times().astype(np.float32)

    
    kf = recorder.kspace_fractions()
    if kf is not None:
        arrays["kspace_fractions"] = kf                         # (samples, masks), float64
        arrays["kspace_names"] = np.array(list(recorder.kspace_masks))
        arrays["norms"] = recorder.relative_norms()             # < 1 only with an absorber

    probes = recorder.probes()
    if probes is not None:
        arrays["probes"] = probes                              # complex128, full precision
        arrays["probe_indices"] = np.asarray(recorder.probe_indices)

    if psi_initial is not None:
        arrays["psi_initial"] = np.asarray(psi_initial)
    if psi_final is not None:
        arrays["psi_final"] = np.asarray(psi_final)
    if extras:
        arrays.update(extras)

    _atomic_savez(path, compressed=True, **arrays)
    return path


def load_run(path):
    """Returns (config_dict, arrays_dict). Re-plot anything, any time, no GPU."""
    data = np.load(path, allow_pickle=False)
    cfg = json.loads(str(data["config_json"]))
    arrays = {k: data[k] for k in data.files if k != "config_json"}
    return cfg, arrays



