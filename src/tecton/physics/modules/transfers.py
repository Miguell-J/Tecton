"""Transferências entre campos para acoplar módulos físicos.

Ref: SPEC_MATH §3, item 3 (termos de acoplamento :math:`\\mathcal C_{m\\leftarrow k}`) e §3.1.
Cada função converte o campo de saída de um módulo na entrada de outro e é diferenciável, de modo
que o gradiente adjunto atravessa o acoplamento. Todas operam em 2D e 3D.

* :func:`cell_gradient` — gradiente, nos centros das células, de um campo nodal Q1;
* :func:`lorentz_force` — :math:`\\mathbf f = \\mathbf J\\times\\mathbf B` (magnetohidrodinâmica
  sem indução: o campo magnético é dado);
* :func:`buoyancy_force` — empuxo de Boussinesq
  :math:`\\mathbf f = -\\beta\\,(T - T_0)\\,\\mathbf g`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from tecton.utils import fem


def cell_gradient(node_field: jax.Array, spacing: tuple[float, ...]) -> jax.Array:
    """:math:`\\nabla u` no centro de cada célula, ``(*nós,)`` → ``(*células, d)``.

    É o gradiente exato do interpolante Q1 no centro do elemento: em cada eixo, a diferença entre
    as médias das duas faces opostas, dividida pelo espaçamento.
    """
    ndim = len(spacing)
    corners = fem.gather_corners(node_field, ndim)  # (*células, 2^d), ordem lexicográfica
    offsets = jnp.asarray(fem.corner_offsets(ndim), node_field.dtype)  # (2^d, d), em {0, 1}
    weights = (2.0 * offsets - 1.0) / (2 ** (ndim - 1))  # ±1/2^(d-1)
    return jnp.einsum("...c,ca->...a", corners, weights) / jnp.asarray(spacing, node_field.dtype)


def lorentz_force(current: jax.Array, magnetic_field: jax.Array | float) -> jax.Array:
    """:math:`\\mathbf J\\times\\mathbf B` por célula, ``(*células, d)``.

    Em 2D a corrente está no plano e ``magnetic_field`` é a componente :math:`B_z` fora do plano
    (escalar ou campo por célula): :math:`\\mathbf f = (J_y B_z,\\ -J_x B_z)`. Em 3D
    ``magnetic_field`` é o vetor :math:`\\mathbf B` (``(3,)`` ou ``(*células, 3)``).
    """
    ndim = current.shape[-1]
    field = jnp.asarray(magnetic_field, current.dtype)
    if ndim == 2:
        return jnp.stack([current[..., 1] * field, -current[..., 0] * field], axis=-1)
    if ndim == 3:
        return jnp.cross(current, jnp.broadcast_to(field, current.shape))
    raise ValueError(f"lorentz_force: corrente com {ndim} componentes; esperado 2 ou 3")


def buoyancy_force(
    temperature: jax.Array,
    gravity: tuple[float, ...],
    expansion: float,
    reference: float = 0.0,
) -> jax.Array:
    """Empuxo de Boussinesq por célula a partir da temperatura nodal.

    :math:`\\mathbf f = -\\beta\\,(T - T_0)\\,\\mathbf g`, com :math:`\\mathbf g` o vetor
    aceleração da gravidade (aponta para baixo): fluido mais quente que :math:`T_0` sobe.
    """
    ndim = len(gravity)
    excess = fem.cell_average(temperature, ndim) - reference
    return -expansion * excess[..., None] * jnp.asarray(gravity, temperature.dtype)
