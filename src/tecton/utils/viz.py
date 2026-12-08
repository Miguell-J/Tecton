"""Visualização agnóstica ao domínio: campos 2D, contorno da SDF, convergência e cortes 3D.

Depende de ``matplotlib`` (dependência opcional ``[viz]``); usa o backend não interativo
``Agg`` quando não há display (Colab/CI). Nenhuma função é chamada dentro de ``jit``.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tecton.utils.grid import Grid


def _plt() -> Any:
    import matplotlib

    if matplotlib.get_backend().lower() not in ("agg", "module://matplotlib_inline.backend_inline"):
        with contextlib.suppress(Exception):  # backend já ativo
            matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_field_2d(
    values: np.ndarray,
    grid: Grid,
    *,
    ax: Any = None,
    title: str = "",
    cmap: str = "viridis",
    sdf: np.ndarray | None = None,
    colorbar: bool = True,
    vmin: float | None = None,
    vmax: float | None = None,
) -> Any:
    """Campo por célula (``grid.shape``) ou por nó (``grid.node_shape``), com contorno φ = 0 opcional."""
    if grid.ndim != 2:
        raise ValueError("plot_field_2d requer grade 2D")
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(
            figsize=(
                6.0 * grid.extent[0] / max(grid.extent),
                6.0 * grid.extent[1] / max(grid.extent) + 0.6,
            )
        )
    v = np.asarray(values)
    extent = (grid.lower[0], grid.upper[0], grid.lower[1], grid.upper[1])
    im = ax.imshow(
        v.T, origin="lower", extent=extent, cmap=cmap, interpolation="nearest", vmin=vmin, vmax=vmax
    )
    if sdf is not None:
        s = np.asarray(sdf)
        pts = grid.cell_centers_np() if s.shape == grid.shape else grid.nodes_np()
        ax.contour(pts[..., 0], pts[..., 1], s, levels=[0.0], colors="w", linewidths=1.2)
    ax.set_title(title)
    ax.set_aspect("equal")
    if colorbar:
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return ax


def plot_history(
    history: dict[str, Sequence[Any]],
    keys: Sequence[str] = ("objective", "violation", "tau"),
    ax: Any = None,
) -> Any:
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(1, len(keys), figsize=(4.0 * len(keys), 3.2))
    axes = np.atleast_1d(ax)
    for a, key in zip(axes, keys, strict=True):
        vals = np.asarray(history[key], dtype=float)
        a.plot(vals, marker="o", ms=3)
        if key in ("violation", "tau") and np.all(vals > 0):
            a.set_yscale("log")
        a.set_title(key)
        a.set_xlabel("iteração externa")
        a.grid(alpha=0.3)
    return axes


def plot_slices_3d(
    values: np.ndarray, grid: Grid, *, title: str = "", cmap: str = "viridis"
) -> Any:
    """Três cortes ortogonais centrais de um campo 3D (células ou nós)."""
    if grid.ndim != 3:
        raise ValueError("plot_slices_3d requer grade 3D")
    plt = _plt()
    v = np.asarray(values)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    mids = [n // 2 for n in v.shape]
    for a, ax in enumerate(axes):
        sl = np.take(v, mids[a], axis=a)
        ax.imshow(sl.T, origin="lower", cmap=cmap)
        ax.set_title(f"{title} corte eixo {a}")
        ax.set_aspect("equal")
    fig.tight_layout()
    return fig


def save_figure(fig_or_ax: Any, path: str | Path, dpi: int = 130) -> Path:
    plt = _plt()
    fig = fig_or_ax if hasattr(fig_or_ax, "savefig") else np.atleast_1d(fig_or_ax)[0].figure
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path
