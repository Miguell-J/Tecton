"""Multigrid prototype for the measurement of DR-0004. NumPy and SciPy only.

This file is a measuring instrument, not part of the engine. It assembles sparse matrices,
which the engine does not do (TEC-ADJ-004), because here the purpose is to count iterations of
candidate preconditioners on real designs before any of them is implemented matrix-free.

Preconditioners compared, all inside the same conjugate gradient loop:

* ``jacobi``        the diagonal preconditioner the engine uses today;
* ``B``             V-cycle with rediscretised coarse problems: the stiffness of a coarse cell
                    is the arithmetic mean of the fine cells it covers (DR-0004, alternative B);
* ``C``             V-cycle with Galerkin coarse operators ``P^T A P`` (alternative C).

Both cycles use linear interpolation ``P``, restriction ``P^T``, damped Jacobi smoothing with
the damping set from an estimate of the largest eigenvalue of ``D^-1 A`` on each level, and an
exact solve on the coarsest level.

Run ``python tools/mg_prototype.py`` for a self-test on a synthetic truss-like design.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

SMOOTHING_TARGET = 4.0 / 3.0  # omega * lambda_max(D^-1 A); must stay below 2
EIGEN_MARGIN = 1.05  # Lanczos estimates lambda_max from below


def assemble(stiffness: np.ndarray, ke: np.ndarray) -> sp.csr_matrix:
    """Global matrix over all unknowns; ``stiffness`` is the coefficient per cell, ``ke`` is for 1.

    Degrees of freedom are ordered as the engine orders them: node index in C order, then
    component. Element corners are in lexicographic order of their binary offsets.
    """
    ndim = stiffness.ndim
    shape = stiffness.shape
    node_shape = tuple(n + 1 for n in shape)
    node_index = np.arange(math.prod(node_shape)).reshape(node_shape)
    corners = [
        node_index[tuple(slice(o, o + n) for o, n in zip(off, shape, strict=True))].ravel()
        for off in itertools.product((0, 1), repeat=ndim)
    ]
    nodes = np.stack(corners, axis=1)  # (cells, 2^d)
    ncomp = ke.shape[0] // nodes.shape[1]
    dofs = (nodes[:, :, None] * ncomp + np.arange(ncomp)).reshape(nodes.shape[0], -1)
    local = dofs.shape[1]
    if ke.shape != (local, local):
        raise ValueError(f"element matrix has shape {ke.shape}, expected {(local, local)}")
    rows = np.repeat(dofs, local, axis=1).ravel()
    cols = np.tile(dofs, (1, local)).ravel()
    vals = (stiffness.reshape(-1, 1) * ke.reshape(1, -1)).ravel()
    size = math.prod(node_shape) * ncomp
    return sp.coo_matrix((vals, (rows, cols)), shape=(size, size)).tocsr()


def _interp_1d(coarse_cells: int) -> sp.csr_matrix:
    rows, cols, vals = [], [], []
    for i in range(coarse_cells + 1):
        rows.append(2 * i)
        cols.append(i)
        vals.append(1.0)
    for i in range(coarse_cells):
        rows += [2 * i + 1, 2 * i + 1]
        cols += [i, i + 1]
        vals += [0.5, 0.5]
    return sp.csr_matrix((vals, (rows, cols)), shape=(2 * coarse_cells + 1, coarse_cells + 1))


def prolongation(coarse_shape: tuple[int, ...], ncomp: int) -> sp.csr_matrix:
    """Linear interpolation of a nodal vector field from the coarse to the fine grid."""
    p = _interp_1d(coarse_shape[0])
    for n in coarse_shape[1:]:
        p = sp.kron(p, _interp_1d(n), format="csr")
    return sp.kron(p, sp.identity(ncomp), format="csr")


def _lambda_max(a: sp.csr_matrix, diagonal: np.ndarray) -> float:
    """Largest eigenvalue of ``D^-1 A``, from the symmetric form ``D^-1/2 A D^-1/2``."""
    scale = sp.diags(1.0 / np.sqrt(diagonal))
    sym = (scale @ a @ scale).tocsr()
    if sym.shape[0] < 400:
        return float(np.linalg.eigvalsh(sym.toarray())[-1])
    value = spla.eigsh(sym, k=1, which="LA", tol=1e-3, return_eigenvectors=False)
    return float(value[0])


@dataclass
class Level:
    a: sp.csr_matrix
    shape: tuple[int, ...]
    p: sp.csr_matrix | None = None  # to this level from the next coarser one
    dinv: np.ndarray | None = None
    omega: float = 0.0
    lambda_max: float = 0.0
    solve: Any = None  # exact solve, coarsest level only


def build_hierarchy(
    stiffness: np.ndarray,
    ke: np.ndarray,
    free: np.ndarray,
    variant: str,
    *,
    omega: float | None = None,
    coarse_sweeps: int = 0,
    max_levels: int | None = None,
) -> list[Level]:
    """Levels from fine to coarse. ``free`` marks the degrees of freedom that are not prescribed.

    A coarse degree of freedom is prescribed when the fine one at the same node is. With
    ``omega`` the damping is that fixed number on every level instead of an eigenvalue estimate.
    With ``coarse_sweeps`` > 0 the coarsest level is smoothed that many times, not solved exactly.
    """
    if variant not in ("B", "C"):
        raise ValueError(f"unknown variant {variant!r}")
    ndim = stiffness.ndim
    mask = free.reshape(-1)
    a = assemble(stiffness, ke)[mask][:, mask].tocsr()
    levels = [Level(a, stiffness.shape)]
    while (
        all(n % 2 == 0 for n in stiffness.shape)
        and min(stiffness.shape) >= 4
        and (max_levels is None or len(levels) < max_levels)
    ):
        coarse_shape = tuple(n // 2 for n in stiffness.shape)
        coarse_free = free[(slice(None, None, 2),) * ndim]
        coarse_mask = coarse_free.reshape(-1)
        p = prolongation(coarse_shape, ke.shape[0] // 2**ndim)[mask][:, coarse_mask].tocsr()
        blocks = tuple(x for n in coarse_shape for x in (n, 2))
        stiffness = stiffness.reshape(blocks).mean(axis=tuple(range(1, 2 * ndim, 2)))
        ke = ke * 2.0 ** (ndim - 2)
        if variant == "B":
            a = assemble(stiffness, ke)[coarse_mask][:, coarse_mask].tocsr()
        else:
            a = (p.T @ levels[-1].a @ p).tocsr()
        levels[-1].p = p
        levels.append(Level(a, coarse_shape))
        free, mask = coarse_free, coarse_mask
    for level in levels if coarse_sweeps else levels[:-1]:
        diagonal = level.a.diagonal()
        level.dinv = 1.0 / diagonal
        if omega is None:
            level.lambda_max = _lambda_max(level.a, diagonal)
            level.omega = SMOOTHING_TARGET / (EIGEN_MARGIN * level.lambda_max)
        else:
            level.omega = omega
    last = levels[-1]
    if coarse_sweeps:

        def smooth_only(r: np.ndarray) -> np.ndarray:
            assert last.dinv is not None
            step = last.omega * last.dinv
            x = step * r
            for _ in range(coarse_sweeps - 1):
                x = x + step * (r - last.a @ x)
            return x

        last.solve = smooth_only
    else:
        last.solve = spla.splu(last.a.tocsc()).solve
    return levels


def v_cycle(levels: list[Level], r: np.ndarray, sweeps: int, index: int = 0) -> np.ndarray:
    """Symmetric V-cycle: ``sweeps`` damped Jacobi steps before and after the coarse correction."""
    level = levels[index]
    if level.p is None:
        return level.solve(r)
    assert level.dinv is not None
    smooth = level.omega * level.dinv
    x = smooth * r
    for _ in range(sweeps - 1):
        x = x + smooth * (r - level.a @ x)
    coarse = v_cycle(levels, level.p.T @ (r - level.a @ x), sweeps, index + 1)
    x = x + level.p @ coarse
    for _ in range(sweeps):
        x = x + smooth * (r - level.a @ x)
    return x


def cycle_work(levels: list[Level], sweeps: int) -> float:
    """Cost of one V-cycle in applications of the fine operator (transfers not counted)."""
    fine = levels[0].a.nnz
    return sum(2 * sweeps * level.a.nnz / fine for level in levels[:-1])


@dataclass
class Solve:
    iterations: int
    true_residual: float
    breakdown: bool


def pcg(a: sp.csr_matrix, b: np.ndarray, precondition: Any, rtol: float, maxiter: int) -> Solve:
    """Preconditioned conjugate gradients from a zero start; stops on ``|r| <= rtol |b|``."""
    x = np.zeros_like(b)
    r = b.copy()
    z = precondition(r)
    p = z.copy()
    rz = float(r @ z)
    target = rtol * float(np.linalg.norm(b))
    k, breakdown = 0, False
    while float(np.linalg.norm(r)) > target and k < maxiter:
        ap = a @ p
        curvature = float(p @ ap)
        if not (curvature > 0.0 and rz > 0.0):
            breakdown = True
            break
        alpha = rz / curvature
        x += alpha * p
        r -= alpha * ap
        z = precondition(r)
        rz_new = float(r @ z)
        p = z + (rz_new / rz) * p
        rz = rz_new
        k += 1
    true = float(np.linalg.norm(b - a @ x)) / float(np.linalg.norm(b))
    return Solve(k, true, breakdown)


def measure(
    stiffness: np.ndarray,
    ke: np.ndarray,
    free: np.ndarray,
    load: np.ndarray,
    *,
    sweeps: tuple[int, ...] = (1, 2),
    rtol: float = 1e-10,
    maxiter: int = 20000,
    max_levels: int | None = None,
) -> dict[str, Any]:
    """Iteration counts and work of each preconditioner on one linear system."""
    mask = free.reshape(-1)
    b = load.reshape(-1)[mask].astype(np.float64)
    out: dict[str, Any] = {"unknowns": int(mask.sum()), "cells": list(stiffness.shape)}
    a = assemble(stiffness, ke)[mask][:, mask].tocsr()
    dinv = 1.0 / a.diagonal()
    base = pcg(a, b, lambda r: dinv * r, rtol, maxiter)
    out["jacobi"] = {"iterations": base.iterations, "work": float(base.iterations),
                     "true_residual": base.true_residual, "breakdown": base.breakdown}
    for variant in ("B", "C"):
        levels = build_hierarchy(stiffness, ke, free, variant, max_levels=max_levels)
        out["levels"] = len(levels)
        for nu in sweeps:
            run = pcg(a, b, lambda r, lv=levels, n=nu: v_cycle(lv, r, n), rtol, maxiter)
            out[f"{variant}{nu}"] = {
                "iterations": run.iterations,
                "work": run.iterations * (1.0 + cycle_work(levels, nu)),
                "true_residual": run.true_residual,
                "breakdown": run.breakdown,
                "lambda_max": [round(level.lambda_max, 4) for level in levels[:-1]],
            }
    return out


# --------------------------------------------------------------------------- #
# Self-test on a synthetic design (does not use the engine)
# --------------------------------------------------------------------------- #
def _q1_plane_stress(hx: float, hy: float, nu: float) -> np.ndarray:
    c = np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, (1.0 - nu) / 2.0]]) / (1.0 - nu**2)
    signs = [(2 * ox - 1, 2 * oy - 1) for ox, oy in itertools.product((0, 1), repeat=2)]
    ke = np.zeros((8, 8))
    g = 1.0 / math.sqrt(3.0)
    for xi, eta in itertools.product((-g, g), repeat=2):
        b = np.zeros((3, 8))
        for n, (sx, sy) in enumerate(signs):
            dx = sx * (1 + sy * eta) / 4 * 2 / hx
            dy = sy * (1 + sx * xi) / 4 * 2 / hy
            b[0, 2 * n], b[1, 2 * n + 1], b[2, 2 * n], b[2, 2 * n + 1] = dx, dy, dy, dx
        ke += b.T @ c @ b * (hx * hy / 4)
    return ke


def _synthetic(cells_y: int, exponent: float = 3.0) -> tuple[np.ndarray, ...]:
    """Half MBB beam 3 x 1 with a truss-like density; returns stiffness, ke, free mask, load."""
    nx, ny = 3 * cells_y, cells_y
    h = 1.0 / cells_y
    x = (np.arange(nx) + 0.5)[:, None] * h
    y = (np.arange(ny) + 0.5)[None, :] * h
    bars = [(0, .04, 3, .04, .05), (0, .96, 2.15, .96, .055), (.03, 0, .03, 1, .04),
            (0, .96, .78, .04, .045), (.78, .04, 1.45, .96, .045), (1.45, .96, 2.1, .04, .045),
            (2.15, .96, 2.97, .04, .055)]
    phi = np.full((nx, ny), 9.0)
    for ax, ay, bx, by, radius in bars:
        dx, dy = bx - ax, by - ay
        t = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0, 1)
        phi = np.minimum(phi, np.hypot(x - ax - t * dx, y - ay - t * dy) - radius)
    rho = 1.0 / (1.0 + np.exp(np.clip(phi / h, -50, 50)))
    stiffness = 1e-4 + rho**exponent * (1.0 - 1e-4)
    free = np.ones((nx + 1, ny + 1, 2), dtype=bool)
    free[0, :, 0] = False  # symmetry plane
    free[nx, 0, 1] = False  # roller
    load = np.zeros((nx + 1, ny + 1, 2))
    load[0, ny, 1] = -1.0
    return stiffness, _q1_plane_stress(h, h, 0.3), free, load


def _self_test() -> None:
    rng = np.random.default_rng(0)
    stiffness, ke, free, _ = _synthetic(20)
    for variant in ("B", "C"):
        levels = build_hierarchy(stiffness, ke, free, variant)
        u, v = rng.standard_normal((2, levels[0].a.shape[0]))
        mu, mv = v_cycle(levels, u, 1), v_cycle(levels, v, 1)
        asym = abs(v @ mu - u @ mv) / abs(v @ mu)
        print(f"variant {variant}: {len(levels)} levels, cycle asymmetry {asym:.1e}, "
              f"u.Mu = {u @ mu:.3e} (must be positive)")
        assert asym < 1e-10 and u @ mu > 0
    uniform = np.ones_like(stiffness)
    lb = build_hierarchy(uniform, ke, free, "B")
    lc = build_hierarchy(uniform, ke, free, "C")
    gap = abs(lb[1].a - lc[1].a).max() / abs(lc[1].a).max()
    print(f"uniform material: rediscretised and Galerkin coarse operators differ by {gap:.1e}")
    assert gap < 1e-12
    print("cells      unknowns  jacobi   B1 (work)     B2 (work)     C1 (work)     C2 (work)")
    for cells_y in (20, 40, 80):
        m = measure(*_synthetic(cells_y))
        cols = "  ".join(f"{m[k]['iterations']:4d} ({m[k]['work']:6.0f})" for k in ("B1", "B2", "C1", "C2"))
        print(f"{3 * cells_y:3d} x {cells_y:<3d}  {m['unknowns']:7d}  {m['jacobi']['iterations']:6d}   {cols}")
        assert not any(m[k]["breakdown"] for k in ("jacobi", "B1", "B2", "C1", "C2"))


if __name__ == "__main__":
    _self_test()
