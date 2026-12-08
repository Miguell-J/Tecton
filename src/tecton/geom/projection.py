"""Projeção de fase: Heaviside suave, delta de interface e máscaras fixas de projeto.

Ref: SPEC_MATH §2.1.

* Eq. (heaviside): :math:`\\rho_\\theta = H_\\varepsilon(-\\phi_\\theta)
  = 1 / (1 + \\exp(\\phi_\\theta / \\varepsilon))`.
* Eq. (delta):     :math:`\\delta_\\varepsilon(\\phi_\\theta) = \\rho_\\theta(1-\\rho_\\theta)/\\varepsilon`.

Convenção de sinal (SPEC_MATH §2.1): :math:`\\phi < 0` na fase sólida/ativa
(:math:`\\rho \\to 1`) e :math:`\\phi > 0` na fase complementar (:math:`\\rho \\to 0`).

Estabilidade numérica
---------------------
* :math:`H_\\varepsilon` é avaliada como ``sigmoid(-phi/eps)``, que não sofre *overflow*
  de ``exp`` para :math:`|\\phi/\\varepsilon| \\gg 1` (inclusive :math:`\\pm\\infty`).
* :math:`\\delta_\\varepsilon` é avaliada como ``sigmoid(z) * sigmoid(-z) / eps`` com
  :math:`z = \\phi/\\varepsilon`. É **algebricamente idêntica** a
  :math:`\\rho(1-\\rho)/\\varepsilon` (pois :math:`1-\\rho = \\sigma(z)`), mas evita o
  cancelamento catastrófico de ``1 - rho`` quando :math:`\\rho \\to 1` em ponto flutuante.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from tecton.geom.sdf import evaluate
from tecton.utils.grid import Grid


def _validate_eps(eps: float | jax.Array) -> None:
    """Valida ε quando o valor é concreto (sob ``jit`` o valor é rastreado e não checado)."""
    if isinstance(eps, jax.core.Tracer):
        return
    values = np.asarray(eps, dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError(f"largura de transição eps deve ser finita e > 0, recebido {eps!r}")


def heaviside(phi: jax.Array, eps: float | jax.Array) -> jax.Array:
    """Heaviside regularizada :math:`H_\\varepsilon(-\\phi)` — Ref: Eq. (heaviside)."""
    _validate_eps(eps)
    phi = jnp.asarray(phi)
    return jax.nn.sigmoid(-phi / eps)


def interface_delta(phi: jax.Array, eps: float | jax.Array) -> jax.Array:
    """Delta de interface :math:`\\delta_\\varepsilon(\\phi) = \\rho(1-\\rho)/\\varepsilon`.

    Ref: Eq. (delta) — forma numericamente estável ``σ(z)σ(-z)/ε``, ``z = φ/ε``.
    """
    _validate_eps(eps)
    z = jnp.asarray(phi) / eps
    return jax.nn.sigmoid(z) * jax.nn.sigmoid(-z) / eps


def density(
    fn: Callable[[jax.Array], jax.Array], points: jax.Array, eps: float | jax.Array
) -> jax.Array:
    """Campo de fase :math:`\\rho_\\theta(\\mathbf{x}) = H_\\varepsilon(-\\phi_\\theta(\\mathbf{x}))`
    avaliado (via ``vmap``) em pontos ``(..., ndim)``."""
    return heaviside(evaluate(fn, points), eps)


def density_on_grid(
    fn: Callable[[jax.Array], jax.Array], grid: Grid, eps: float | jax.Array
) -> jax.Array:
    """:math:`\\rho_\\theta` nos centros das células da grade (forma ``grid.shape``)."""
    return density(fn, grid.cell_centers(), eps)


def phase_measure(rho: jax.Array, weights: jax.Array | float) -> jax.Array:
    """Medida da fase ativa :math:`|\\Omega_s|_\\varepsilon = \\int_\\Omega \\rho\\,d\\mathbf{x}`
    (área em 2D, volume em 3D) por quadratura com pesos ``weights``."""
    return jnp.sum(jnp.asarray(rho) * weights)


class DesignMask(eqx.Module):
    """Regiões fixas (*non-design*): sempre sólidas (``solid``) ou sempre vazias (``void``).

    As máscaras são booleanas, com a forma do campo de densidade (tipicamente
    ``grid.shape``). Uma célula não pode ser simultaneamente sólida e vazia.
    """

    solid: jax.Array
    void: jax.Array

    def __init__(self, solid: jax.Array | np.ndarray, void: jax.Array | np.ndarray | None = None):
        solid_np = np.asarray(solid, dtype=bool)
        void_np = np.zeros_like(solid_np) if void is None else np.asarray(void, dtype=bool)
        if solid_np.shape != void_np.shape:
            raise ValueError(
                f"máscaras solid {solid_np.shape} e void {void_np.shape} têm formas diferentes"
            )
        if np.any(solid_np & void_np):
            raise ValueError("uma célula não pode ser simultaneamente sólida e vazia")
        self.solid = jnp.asarray(solid_np)
        self.void = jnp.asarray(void_np)

    @classmethod
    def from_predicates(
        cls,
        grid: Grid,
        solid: Callable[[np.ndarray], np.ndarray] | None = None,
        void: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> DesignMask:
        """Constrói as máscaras avaliando predicados nos centros das células."""
        s = grid.cell_mask(solid) if solid is not None else np.zeros(grid.shape, bool)
        v = grid.cell_mask(void) if void is not None else np.zeros(grid.shape, bool)
        return cls(s, v)

    @property
    def free(self) -> jax.Array:
        return ~(self.solid | self.void)


def apply_design_mask(rho: jax.Array, mask: DesignMask | None) -> jax.Array:
    """Impõe as regiões fixas: :math:`\\rho = 1` em ``solid`` e :math:`\\rho = 0` em ``void``.

    A sensibilidade :math:`\\partial\\rho_{\\mathrm{eff}}/\\partial\\rho` é nula nas células fixas.
    """
    if mask is None:
        return rho
    rho = jnp.asarray(rho)
    if rho.shape != mask.solid.shape:
        raise ValueError(f"densidade {rho.shape} incompatível com a máscara {mask.solid.shape}")
    one = jnp.ones_like(rho)
    zero = jnp.zeros_like(rho)
    return jnp.where(mask.solid, one, jnp.where(mask.void, zero, rho))


def recommended_min_eps(grid: Grid, factor: float = 1.0) -> float:
    """:math:`\\varepsilon_{\\min} \\sim h` (SPEC_MATH §2.1): ``factor * min(spacing)``."""
    if not (math.isfinite(factor) and factor > 0):
        raise ValueError("factor deve ser finito e > 0")
    return factor * grid.min_spacing
