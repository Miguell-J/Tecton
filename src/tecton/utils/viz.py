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


def solid_quads(solid: np.ndarray) -> np.ndarray:
    """Quadriláteros que desenham as células sólidas, como índices planos de nós ``(m, 4)``.

    Em 2D, as próprias células; em 3D, as faces entre uma célula sólida e o vazio ou o exterior.
    """
    solid = np.asarray(solid, bool)
    nodes = np.arange(np.prod([n + 1 for n in solid.shape])).reshape([n + 1 for n in solid.shape])
    ring = ((0, 0), (1, 0), (1, 1), (0, 1))
    if solid.ndim == 2:
        cell = np.argwhere(solid)
        return np.stack([nodes[tuple((cell + o).T)] for o in ring], axis=1)
    faces = []
    padded = np.pad(solid, 1)
    for axis in range(3):
        for side in (0, 1):
            beyond = np.roll(padded, 1 - 2 * side, axis)[1:-1, 1:-1, 1:-1]
            cell = np.argwhere(solid & ~beyond)
            corners = []
            for a, b in ring:
                offset = np.zeros(3, int)
                offset[axis] = side
                offset[[k for k in range(3) if k != axis]] = a, b
                corners.append(nodes[tuple((cell + offset).T)])
            faces.append(np.stack(corners, axis=1))
    return np.concatenate(faces)


def draw_mode(
    ax: Any, grid: Grid, solid: np.ndarray, mode: np.ndarray, amplitude: float = 0.12
) -> None:
    """Forma deformada das células sólidas, colorida pelo módulo do deslocamento.

    A amplitude é só do desenho: o maior deslocamento vale ``amplitude`` vezes o maior lado do
    domínio. Um modo natural não tem amplitude física.
    """
    from matplotlib.collections import PolyCollection
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    size = np.linalg.norm(mode, axis=-1)
    quads = solid_quads(solid)
    used = size.ravel()[quads]
    top = float(used.max()) if used.size and used.max() > 0 else 1.0
    rest = grid.nodes_np().reshape(-1, grid.ndim)
    moved = rest + amplitude * max(grid.extent) / top * mode.reshape(-1, grid.ndim)
    color = _plt().get_cmap("Blues")(0.25 + 0.7 * used.mean(axis=1) / top)
    if grid.ndim == 2:
        ax.add_collection(PolyCollection(rest[quads], facecolors="#DEDEE3", edgecolors="none"))
        ax.add_collection(
            PolyCollection(moved[quads], facecolors=color, edgecolors=color, linewidths=0.4)
        )
        ax.set_aspect("equal")
    else:
        ax.add_collection3d(
            Poly3DCollection(moved[quads], facecolors=color, edgecolors="#00000022", linewidths=0.2)
        )
        ax.set_box_aspect(grid.extent, zoom=1.35)
    margin = (1.1 if grid.ndim == 2 else 0.4) * abs(amplitude) * max(grid.extent)
    for axis, lo, hi in zip("xyz", grid.lower, grid.upper, strict=False):
        getattr(ax, f"set_{axis}lim")(lo - margin, hi + margin)
    ax.set_axis_off()


def animate_mode(
    path: str | Path,
    grid: Grid,
    solid: np.ndarray,
    mode: np.ndarray,
    title: str = "",
    frames: int = 24,
) -> Path:
    """Um período do modo, em GIF. O tempo e a amplitude são do desenho, não da estrutura."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt = _plt()
    fig = plt.figure(figsize=(6.4, 4.0))
    ax = fig.add_subplot(projection="3d" if grid.ndim == 3 else None)
    margin = (0.13 if grid.ndim == 2 else 0.05) * max(grid.extent)

    def frame(i: int) -> list[Any]:
        ax.clear()
        phase = float(np.cos(2 * np.pi * i / frames))
        draw_mode(ax, grid, solid, mode, 0.12 * phase)
        for axis, lo, hi in zip("xyz", grid.lower, grid.upper, strict=False):
            getattr(ax, f"set_{axis}lim")(lo - margin, hi + margin)
        ax.set_title(title, fontsize=10)
        return []

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, frame, frames=frames).save(path, writer=PillowWriter(fps=20), dpi=80)
    plt.close(fig)
    return path


def save_figure(fig_or_ax: Any, path: str | Path, dpi: int = 130) -> Path:
    plt = _plt()
    fig = fig_or_ax if hasattr(fig_or_ax, "savefig") else np.atleast_1d(fig_or_ax)[0].figure
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path
