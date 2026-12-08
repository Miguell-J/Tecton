"""Conectividade algébrica da grade de células por faces, com fronteira de Neumann."""

from __future__ import annotations

import math
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.special import expit

_VOID = 1e-4
_SLOPE = 24.0


@lru_cache(maxsize=8)
def _edges(shape: tuple[int, ...], spacing: tuple[float, ...]) -> tuple[np.ndarray, ...]:
    if len(shape) not in (2, 3) or len(shape) != len(spacing) or any(n < 1 for n in shape):
        raise ValueError("a grade deve ter dimensões positivas em 2D ou 3D")
    if any(not math.isfinite(h) or h <= 0 for h in spacing):
        raise ValueError("os espaçamentos devem ser finitos e positivos")
    cells = np.arange(math.prod(shape)).reshape(shape)
    starts, ends, scales = [], [], []
    for axis, h in enumerate(spacing):
        rows = np.moveaxis(cells, axis, 0)
        starts.append(rows[:-1].ravel())
        ends.append(rows[1:].ravel())
        scales.append(np.full(rows[:-1].size, h**-2))
    return np.concatenate(starts), np.concatenate(ends), np.concatenate(scales)


def reference_gap(shape: tuple[int, ...], spacing: tuple[float, ...]) -> float:
    """Primeiro modo não constante da caixa cheia na mesma discretização."""
    return min(
        (2 * math.sin(math.pi / (2 * n)) / h) ** 2
        for n, h in zip(shape, spacing, strict=True)
        if n > 1
    )


def _laplacian(n: int, i: np.ndarray, j: np.ndarray, w: np.ndarray) -> sparse.csr_matrix:
    adjacency = sparse.csr_matrix((w, (i, j)), shape=(n, n))
    adjacency = adjacency + adjacency.T
    return sparse.diags(np.asarray(adjacency.sum(axis=1)).ravel()) - adjacency


def _second(
    laplacian: sparse.csr_matrix, mass: np.ndarray, reference: float
) -> tuple[float, np.ndarray]:
    if len(mass) <= 8:
        values, modes = eigh(laplacian.toarray(), np.diag(mass))
    else:
        values, modes = eigsh(
            laplacian,
            k=2,
            M=sparse.diags(mass),
            sigma=-reference * 1e-2,
            which="LM",
            tol=1e-9,
            v0=np.random.default_rng(42).normal(size=len(mass)),
        )
    idx = np.argsort(values)[1]
    return float(values[idx]), modes[:, idx]


def solid_gap(density: np.ndarray, spacing: tuple[float, ...]) -> float:
    """λ₂ relativo, no sólido rho > 0.5. Por convenção, 0 com menos de dois vértices."""
    density = np.asarray(density)
    i, j, scales = _edges(density.shape, spacing)
    active = density.ravel() > 0.5
    count = int(active.sum())
    if count < 2:
        return 0.0
    ids = np.cumsum(active) - 1
    keep = active[i] & active[j]
    laplacian = _laplacian(count, ids[i[keep]], ids[j[keep]], scales[keep])
    if connected_components(laplacian, directed=False, return_labels=False) != 1:
        return 0.0
    reference = reference_gap(density.shape, spacing)
    value, _ = _second(laplacian, np.ones(count), reference)
    return value / reference


def _mode(density: np.ndarray, spacing: tuple[float, ...]) -> np.ndarray:
    flat = np.asarray(density, dtype=np.float64).ravel()
    phase = expit(_SLOPE * (flat - 0.5))
    conductivity = _VOID + (1 - _VOID) * phase
    mass = _VOID**2 + (1 - _VOID**2) * phase
    i, j, scales = _edges(density.shape, spacing)
    a, b = conductivity[i], conductivity[j]
    weights = scales * (2 * a * b / (a + b))
    _, vector = _second(
        _laplacian(flat.size, i, j, weights), mass, reference_gap(density.shape, spacing)
    )
    return vector.astype(density.dtype).reshape(density.shape)


def relaxed_gap(density: jax.Array, spacing: tuple[float, ...]) -> jax.Array:
    """λ₂ relativo suavizado. Derivada de Rayleigh para um autovalor simples."""
    rho = jnp.asarray(density, dtype=jnp.result_type(density, jnp.float32))
    i, j, scales = _edges(rho.shape, spacing)
    if rho.size < 2:
        raise ValueError("a relaxação requer pelo menos duas células")
    mode = jax.pure_callback(
        partial(_mode, spacing=spacing),
        jax.ShapeDtypeStruct(rho.shape, rho.dtype),
        jax.lax.stop_gradient(rho),
        vmap_method="sequential",
    ).ravel()
    phase = jax.nn.sigmoid(_SLOPE * (rho.ravel() - 0.5))
    conductivity = _VOID + (1 - _VOID) * phase
    mass = _VOID**2 + (1 - _VOID**2) * phase
    a, b = conductivity[i], conductivity[j]
    weights = jnp.asarray(scales, dtype=rho.dtype) * (2 * a * b / (a + b))
    energy = jnp.sum(weights * (mode[i] - mode[j]) ** 2)
    return energy / (jnp.sum(mass * mode**2) * reference_gap(rho.shape, spacing))
