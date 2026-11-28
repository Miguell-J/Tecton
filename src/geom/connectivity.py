"""Conectividade da fase sólida por persistência H₀ no grafo de células vizinhas por face."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np


def _death_indices(field: np.ndarray) -> np.ndarray:
    """Filtração decrescente. Cada pico morre ao se unir a uma componente mais antiga."""
    field = np.asarray(field)
    order = np.argsort(-field.ravel(), kind="stable").tolist()
    parent = [-1] * field.size
    priority = [0] * field.size
    death = np.arange(field.size, dtype=np.int32)
    strides = [math.prod(field.shape[a + 1 :]) for a in range(field.ndim)]

    def root(cell: int) -> int:
        while cell != parent[cell]:
            parent[cell] = parent[parent[cell]]
            cell = parent[cell]
        return cell

    for rank, cell in enumerate(order):
        parent[cell] = cell
        priority[cell] = rank
        component = cell
        for size, stride in zip(field.shape, strides, strict=True):
            coordinate = (cell // stride) % size
            for neighbor, inside in (
                (cell - stride, coordinate > 0),
                (cell + stride, coordinate + 1 < size),
            ):
                if inside and parent[neighbor] >= 0:
                    other = root(neighbor)
                    if component != other:
                        if priority[other] < priority[component]:
                            component, other = other, component
                        parent[other] = component
                        death[other] = cell
    return death


def connectivity_metrics(
    density: jax.Array, threshold: float = 0.5, margin: float = 0.02
) -> tuple[jax.Array, jax.Array]:
    """Violação e β₀ exato. Excesso topológico para uma única componente robusta em torno de `threshold`.

    O pareamento H₀ é combinatório. Para uma ordenação fixa, o gradiente atua nas
    densidades das células críticas. Empates usam a ordem lexicográfica da grade.
    """
    density = jnp.asarray(density, dtype=jnp.result_type(density, jnp.float32))
    if density.ndim not in (2, 3) or not density.size:
        raise ValueError("a densidade deve ser uma grade 2D ou 3D não vazia")
    if not 0 < margin < min(threshold, 1.0 - threshold):
        raise ValueError("a banda deve ter largura positiva e estar dentro de (0, 1)")
    ids = jax.pure_callback(
        _death_indices,
        jax.ShapeDtypeStruct((density.size,), jnp.int32),
        jax.lax.stop_gradient(density),
        vmap_method="sequential",
    )
    births = density.ravel()
    deaths = births[ids]
    # A barra essencial e as de persistência zero têm nascimento igual à morte
    # nesta representação. A primeira é tratada pelo máximo do campo.
    cost = jnp.minimum(
        births - deaths, jnp.minimum(births - (threshold - margin), threshold + margin - deaths)
    )
    maximum = jnp.max(births)
    violation = jnp.sum(jax.nn.relu(cost)) + jax.nn.relu(threshold + margin - maximum)
    components = jnp.sum((births > threshold) & (deaths <= threshold)) + (maximum > threshold)
    return violation, components


def connectivity_violation(
    density: jax.Array, threshold: float = 0.5, margin: float = 0.02
) -> jax.Array:
    """Escalar diferenciável por partes para o Lagrangiano Aumentado."""
    return connectivity_metrics(density, threshold, margin)[0]
