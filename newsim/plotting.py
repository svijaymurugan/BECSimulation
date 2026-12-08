"""Figures. Every function RETURNS a figure and saves nothing.

That one decision is what makes these usable both in a notebook (Jupyter
displays a returned figure) and in a batch script (call .savefig yourself).
Your original fused create-and-save-and-close, which is why interactive use
was impossible.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.pyplot import Figure
import numpy as np
from pathlib import Path
import torch


def density_map(field, xmesh, ymesh, *, title="", xlabel="", ylabel="",
                cbar_label="Density", ax=None, **pcolormesh_kw):
    """One 2-D density panel. This replaces six near-identical blocks."""
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    im = ax.pcolormesh(xmesh, ymesh, field, **pcolormesh_kw)
    ax.set_aspect("equal", "box")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.4)
    fig.colorbar(im, ax=ax, label=cbar_label)
    fig.tight_layout()
    return fig


def energy_history(times, energies, columns, *, title="Energy contributions"):
    """The legend comes from the data. Add an interaction term and this
    updates itself - which is the whole point of finding 3.4."""
    fig, ax = plt.subplots()
    for k, name in enumerate(columns):
        ax.plot(times, energies[:, k], label=name)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Energy (unitless)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    return fig


def mode_spectrogram(k_axis, times, amplitudes, *, title="", noise_floor=1e-10):
    from matplotlib.colors import LogNorm
    fig, ax = plt.subplots()
    vmax = max(float(np.max(amplitudes)), noise_floor * 10)
    im = ax.pcolormesh(k_axis, times, amplitudes, shading="auto", cmap="magma",
                       norm=LogNorm(vmin=noise_floor, vmax=vmax))
    ax.set_xlabel("Unitless momentum")
    ax.set_ylabel("Time (s)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Amplitude")
    fig.tight_layout()
    return fig

def waist_history(times, waist, *, title="Cloud size"):
    """<r^2> (old runs, 1-D) or <x^2>, <y^2>, <z^2> (n, 3), in oscillator units."""
    fig, ax = plt.subplots()
    if waist.ndim == 1:
        ax.plot(times, waist, label=r"$\langle r^2 \rangle$")
    else:
        for j, axis in enumerate("xyz"):
            ax.plot(times, waist[:, j], label=rf"$\langle {axis}^2 \rangle$")
    ax.set_xlabel("Time (s)"); ax.set_ylabel(r"size / $\ell^2$")
    ax.set_title(title); ax.legend(); ax.grid(True, alpha=0.4)
    fig.tight_layout()
    return fig


def aspect_history(times, waist, *, title="Aspect ratio"):
    """sqrt(<z^2>/<x^2>): the shape response to the quadrupolar g2 term."""
    fig, ax = plt.subplots()
    ax.plot(times, np.sqrt(waist[:, 2] / waist[:, 0]))
    ax.axhline(1.0, color="k", lw=0.5)
    ax.set_xlabel("Time (s)"); ax.set_ylabel(r"$\sqrt{\langle z^2\rangle/\langle x^2\rangle}$")
    ax.set_title(title); ax.grid(True, alpha=0.4)
    fig.tight_layout()
    return fig

# --- plotting.py ---
def standard_set(arrays, *, out_dir=None, gif_fps=2, scale="linear") -> dict:
    """Every routine figure for a run, keyed by name. Static figures are
    returned unsaved; GIFs must be written to disk, so they need out_dir.
    Takes only arrays - works identically on a live run or a loaded npz.
    """
    t = arrays["times"]
    figs = {"energies": energy_history(t, arrays["energies"], list(arrays["columns"]))}

    if "waist" in arrays:
        figs["waist"] = waist_history(t, arrays["waist"])
        if arrays["waist"].ndim == 2:
            figs["aspect"] = aspect_history(t, arrays["waist"])

    if "kx_amplitudes" in arrays:
        figs["modes_kx"] = mode_spectrogram(arrays["kx_axis"], t,
                                            arrays["kx_amplitudes"], title="kx spectrum")
        figs["modes_kz"] = mode_spectrogram(arrays["kz_axis"], t,
                                            arrays["kz_amplitudes"], title="kz spectrum")

    gif_paths = {}
    if "frames_xy" in arrays and out_dir is not None:
        gif_paths = density_gifs(arrays, out_dir, scale=scale, fps=gif_fps)
    return figs, gif_paths


def _frame_times(arrays, n):
    if "frame_times" in arrays:
        return arrays["frame_times"]
    return np.linspace(0, arrays["times"][-1], n)


def _plane(arrays, plane):
    """(frames, horizontal axis, vertical axis) for 'xy' or 'xz'."""
    x = arrays["x_axis"]
    return arrays[f"frames_{plane}"], x, (x if plane == "xy" else arrays["z_axis"])


def density_gifs(arrays, out_dir, *, scale="power", fps=15, planes=("xy", "xz"),
                 prefix="", title="", zoom=None):
    """Column-density GIFs, one per plane, written to out_dir/<prefix>density_<plane>.gif.
    Colour scale is fixed over the whole run so frames are comparable.

    A plane more than 2.5x longer than wide (a cigar's xz) is drawn with its long
    axis horizontal in a figure of matching shape, with >= 1 pixel per grid
    point: squeezed into a square figure it becomes a sliver, and fine stripes
    alias into a coarse moire. zoom (in l) also writes <prefix>density_<plane>_zoom.gif
    of the central |h|, |v| < zoom, where stripes finer than the pixel pitch of
    the full view can be seen."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for plane in planes:
        if f"frames_{plane}" not in arrays:
            continue
        F, h, v = _plane(arrays, plane)
        t = _frame_times(arrays, len(F))
        views = [("", F, h, v)]
        if zoom:
            hi, vi = np.abs(h) < zoom, np.abs(v) < zoom
            if not (hi.all() and vi.all()):
                views.append(("_zoom", F[:, hi][:, :, vi], h[hi], v[vi]))
        for suffix, Fv, hv, vv in views:
            hl, vl = f"{plane[0]}/l", f"{plane[1]}/l"
            ext_h, ext_v = np.ptp(hv), np.ptp(vv)
            if ext_v > 2.5 * ext_h:                       # long axis horizontal
                Fv, hv, vv, hl, vl = Fv.transpose(0, 2, 1), vv, hv, vl, hl
                ext_h, ext_v = ext_v, ext_h
            figsize, dpi = None, 100
            if ext_h > 2.5 * ext_v:
                width = 12.0
                figsize = (width + 1.6, max(2.6, width * ext_v / ext_h + 1.6))
                dpi = int(np.clip(np.ceil(len(hv) / (0.8 * width)), 100, 200))  # axes ~80% of width
            H, V = np.meshgrid(hv, vv, indexing="ij")
            paths[f"gif_{plane}{suffix}"] = animate_density(
                Fv, H, V, t, path=out / f"{prefix}density_{plane}{suffix}.gif",
                title=f"{title}{plane.upper()} column density"
                      + (f"  (central |{plane[0]}|,|{plane[1]}| < {zoom:g} l)" if suffix else ""),
                x_label=hl, y_label=vl, fps=fps, scale=scale, figsize=figsize, dpi=dpi)
    return paths


def difference_gif(arrays_g2, arrays_ctl, path, *, plane="xz", zoom=None, fps=15):
    """GIF of (g2 run - control run) column density, each frame scaled to its
    own peak so the pattern stays visible; the peak is printed in the title so
    the amplitude is not lost. The two runs must share grid and frame times."""
    from matplotlib.animation import FuncAnimation
    from matplotlib.colors import Normalize

    A, h, v = _plane(arrays_g2, plane)
    B, _, _ = _plane(arrays_ctl, plane)
    n = min(len(A), len(B))
    D = A[:n].astype(np.float64) - B[:n]
    t = _frame_times(arrays_g2, n)
    if zoom:
        hi, vi = np.abs(h) < zoom, np.abs(v) < zoom
        D, h, v = D[:, hi][:, :, vi], h[hi], v[vi]
    H, V = np.meshgrid(h, v, indexing="ij")

    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.pcolormesh(H, V, D[0], cmap="RdBu_r", shading="auto",
                       norm=Normalize(-1, 1))
    ax.set_aspect("equal", "box")
    ax.set_xlabel(f"{plane[0]}/l"); ax.set_ylabel(f"{plane[1]}/l")
    ttl = ax.set_title("")
    fig.colorbar(im, ax=ax, label="(g2 - control) / peak of frame")

    def update(k):
        s = float(np.abs(D[k]).max())
        im.set_array((D[k] / s if s > 0 else D[k]).ravel())
        ttl.set_text(f"t = {t[k]*1e3:.2f} ms    peak {s:.2e}")
        return im, ttl

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, update, frames=n, blit=False).save(path, writer="pillow", fps=fps)
    plt.close(fig)
    return Path(path)


def save_set(figs: dict, directory, *, dpi=300, close=True):
    """Write every Figure in the dict. Non-Figure entries (GIF paths) are
    already on disk, so skip them."""
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    written = []
    for name, value in figs.items():
        if not isinstance(value, Figure):
            written.append(value)       # already a path; nothing to do
            continue
        p = directory / f"{name}.png"
        value.savefig(p, dpi=dpi)
        if close:
            plt.close(value)
        written.append(p)
    return written


def animate_density(frames, xmesh, ymesh, times, *, path, title="",
                    x_label="x/l", y_label="y/l", fps=20, cmap="magma",
                    scale="linear", decades=3, clip_percentile=None,
                    per_frame=False, figsize=None, dpi=100):
    """Write a GIF from recorded density frames.

    scale: "linear" | "log" | "power"
    decades: for log, how many decades below vmax to show (3 is usually right)
    clip_percentile: e.g. 99.5, to stop a thin peak eating the dynamic range
    per_frame: rescale each frame independently. Makes every frame well-exposed
        but DESTROYS comparability between frames - an expanding, thinning cloud
        will look like it is not changing. The title is marked when this is on.
    """
    from matplotlib.animation import FuncAnimation
    from matplotlib.colors import LogNorm, Normalize, PowerNorm

    def limits(data):
        vmax = (float(np.percentile(data, clip_percentile)) if clip_percentile
                else float(np.max(data)))
        vmax = max(vmax, 1e-300)
        if scale == "log":
            return LogNorm(vmin=vmax * 10.0**(-decades), vmax=vmax)
        if scale == "power":
            return PowerNorm(gamma=0.4, vmin=0.0, vmax=vmax)
        return Normalize(vmin=0.0, vmax=vmax)

    norm = limits(frames)          # from the whole stack, unless per_frame

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.pcolormesh(xmesh, ymesh, frames[0], norm=norm, cmap=cmap,
                       shading="auto")
    ax.set_aspect("equal", "box")
    ax.set_xlabel(x_label); ax.set_ylabel(y_label)
    title_artist = ax.set_title("")
    fig.colorbar(im, ax=ax, label="Column density",
                 **({} if figsize is None else dict(fraction=0.03, pad=0.02)))
    if title:
        fig.suptitle(title + ("  [per-frame scale]" if per_frame else ""))

    def update(k):
        im.set_array(frames[k].ravel())
        if per_frame:
            im.set_norm(limits(frames[k]))
        title_artist.set_text(f"t = {times[k]*1e3:.2f} ms")
        return im, title_artist

    anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
    anim.save(path, writer="pillow", fps=fps, dpi=dpi)
    plt.close(fig)
    return path