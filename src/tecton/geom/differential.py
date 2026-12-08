"""Operadores diferenciais exatos via diferenciação automática (JAX AD).

Ref: SPEC_MATH §2.2.

* Eq. (mean_curvature):

  .. math::
     \\mathbf n = \\frac{\\nabla\\phi}{\\|\\nabla\\phi\\|_\\delta},\\qquad
     H = \\frac{1}{d-1}\\,\\nabla\\cdot\\Big(\\frac{\\nabla\\phi}{\\|\\nabla\\phi\\|_\\delta}\\Big),
     \\qquad \\|\\mathbf v\\|_\\delta = \\sqrt{\\|\\mathbf v\\|_2^2 + \\delta^2}.

* Eq. (geom_reg): :math:`\\mathcal R_{\\mathrm{geom}} = \\beta_{\\mathrm{eik}}\\int(\\|\\nabla\\phi\\|-1)^2
  + \\beta_{\\mathrm{area}}\\int\\delta_\\varepsilon(\\phi)\\|\\nabla\\phi\\|
  + \\beta_{\\mathrm{curv}}\\int\\delta_\\varepsilon(\\phi)H^2`.

Implementação da curvatura
--------------------------
:func:`mean_curvature` usa a identidade **exata** (derivada analiticamente a partir da
Eq. (mean_curvature), sem aproximação) com :math:`\\mathbf g = \\nabla\\phi`,
:math:`\\mathsf H = \\nabla^2\\phi` e :math:`s = \\|\\mathbf g\\|_\\delta`:

.. math::
   \\nabla\\cdot\\Big(\\frac{\\mathbf g}{s}\\Big)
   = \\frac{\\operatorname{tr}\\mathsf H}{s} - \\frac{\\mathbf g^{\\mathsf T}\\mathsf H\\,\\mathbf g}{s^3},

pois :math:`\\partial_i s = (\\mathsf H\\mathbf g)_i / s`. A forma literal (divergência por
``jacfwd`` da normal) está em :func:`mean_curvature_divergence`; ambas são comparadas nos
testes. O fator é sempre ``1/(ndim - 1)`` (guardrail §2.2).

Decisões de estabilidade (guardrail §3.3)
-----------------------------------------
Toda norma de :math:`\\nabla\\phi` usa :math:`\\|\\cdot\\|_\\delta` com :math:`\\delta=10^{-6}`
(``sqrt(sum(g**2) + 1e-12)``). No termo Eikonal e de perímetro a especificação escreve
:math:`\\|\\cdot\\|_2`, que não é diferenciável em :math:`\\nabla\\phi = 0`; a troca por
:math:`\\|\\cdot\\|_\\delta` altera o integrando em :math:`O(\\delta^2) = O(10^{-12})` e é
reportada como decisão explícita (não é uma mudança da formulação).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple, cast

import jax
import jax.numpy as jnp

from tecton.geom.projection import heaviside, interface_delta
from tecton.geom.sdf import ScalarField
from tecton.utils.grid import validate_ndim

DEFAULT_DELTA: float = 1e-6


def safe_norm(v: jax.Array, delta: float = DEFAULT_DELTA, axis: int = -1) -> jax.Array:
    """:math:`\\|\\mathbf v\\|_\\delta = \\sqrt{\\|\\mathbf v\\|_2^2 + \\delta^2}` — Ref: Eq. (mean_curvature)."""
    v = jnp.asarray(v)
    return jnp.sqrt(jnp.sum(v * v, axis=axis) + delta * delta)


def _check_points(x: jax.Array) -> tuple[jax.Array, int]:
    x = jnp.asarray(x)
    if x.ndim < 1:
        raise ValueError("pontos devem ter forma (..., ndim)")
    if not jnp.issubdtype(x.dtype, jnp.floating):
        x = x.astype(jnp.result_type(float))
    return x, validate_ndim(int(x.shape[-1]))


def _map(f: Callable[[jax.Array], object], x: jax.Array) -> object:
    """Aplica ``f`` (definida para um ponto ``(ndim,)``) a ``(..., ndim)`` via ``vmap``."""
    lead = x.shape[:-1]
    flat = x.reshape((-1, x.shape[-1]))
    out = jax.vmap(f)(flat)
    return jax.tree_util.tree_map(lambda a: a.reshape(lead + a.shape[1:]), out)


# --------------------------------------------------------------------------- #
# Derivadas pontuais
# --------------------------------------------------------------------------- #
def _value_grad_hessian(fn: ScalarField, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """(φ, ∇φ, ∇²φ) num único passe *forward-over-reverse*."""

    def vg(y: jax.Array) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        v, g = jax.value_and_grad(fn)(y)
        return g, (v, g)

    hess, (val, grad) = jax.jacfwd(vg, has_aux=True)(x)
    return val, grad, hess


def _curvature_from_derivatives(grad: jax.Array, hess: jax.Array, delta: float) -> jax.Array:
    """:math:`H = \\frac{1}{d-1}\\big(\\operatorname{tr}\\mathsf H/s - \\mathbf g^T\\mathsf H\\mathbf g/s^3\\big)`."""
    ndim = grad.shape[-1]
    s = safe_norm(grad, delta)
    trace = jnp.trace(hess, axis1=-2, axis2=-1)
    ghg = jnp.einsum("...i,...ij,...j->...", grad, hess, grad)
    div_n = trace / s - ghg / (s * s * s)
    return div_n / (ndim - 1)


class GeometricFields(NamedTuple):
    """Campos geométricos avaliados em pontos ``(..., ndim)``."""

    phi: jax.Array  # (...)
    grad: jax.Array  # (..., ndim)
    grad_norm: jax.Array  # (...)  ‖∇φ‖_δ
    normal: jax.Array  # (..., ndim)
    mean_curvature: jax.Array | None  # (...) ou None se não solicitada


def geometric_fields(
    fn: ScalarField, x: jax.Array, *, delta: float = DEFAULT_DELTA, curvature: bool = True
) -> GeometricFields:
    """Avalia φ, ∇φ, ‖∇φ‖_δ, n e (opcionalmente) H com um único traçado AD por ponto."""
    x, _ = _check_points(x)
    if curvature:

        def point(y: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
            v, g, h = _value_grad_hessian(fn, y)
            return v, g, _curvature_from_derivatives(g, h, delta)

        val, grad, curv = cast(tuple[jax.Array, jax.Array, jax.Array], _map(point, x))
    else:
        val, grad = cast(tuple[jax.Array, jax.Array], _map(jax.value_and_grad(fn), x))
        curv = None
    norm = safe_norm(grad, delta)
    return GeometricFields(val, grad, norm, grad / norm[..., None], curv)


def value(fn: ScalarField, x: jax.Array) -> jax.Array:
    x, _ = _check_points(x)
    return _map(fn, x)  # type: ignore[return-value]


def gradient(fn: ScalarField, x: jax.Array) -> jax.Array:
    """:math:`\\nabla\\phi` exato por AD reversa, em pontos ``(..., ndim)``."""
    x, _ = _check_points(x)
    return _map(jax.grad(fn), x)  # type: ignore[return-value]


def hessian(fn: ScalarField, x: jax.Array) -> jax.Array:
    """:math:`\\nabla^2\\phi` (forma ``(..., ndim, ndim)``)."""
    x, _ = _check_points(x)
    return _map(jax.hessian(fn), x)  # type: ignore[return-value]


def normal(fn: ScalarField, x: jax.Array, delta: float = DEFAULT_DELTA) -> jax.Array:
    """Normal unitária exterior :math:`\\mathbf n = \\nabla\\phi/\\|\\nabla\\phi\\|_\\delta`.

    Ref: Eq. (mean_curvature). Aponta da fase sólida (φ<0) para a complementar (φ>0).
    """
    g = gradient(fn, x)
    return g / safe_norm(g, delta)[..., None]


def mean_curvature(fn: ScalarField, x: jax.Array, delta: float = DEFAULT_DELTA) -> jax.Array:
    """Curvatura média :math:`H = \\frac{1}{d-1}\\nabla\\cdot\\mathbf n` — Ref: Eq. (mean_curvature).

    Convenção: :math:`H = 1/R > 0` numa esfera/círculo de raio R com sólido no interior.
    """
    x, _ = _check_points(x)

    def point(y: jax.Array) -> jax.Array:
        _, g, h = _value_grad_hessian(fn, y)
        return _curvature_from_derivatives(g, h, delta)

    return _map(point, x)  # type: ignore[return-value]


def mean_curvature_divergence(
    fn: ScalarField, x: jax.Array, delta: float = DEFAULT_DELTA
) -> jax.Array:
    """Forma literal da Eq. (mean_curvature): :math:`\\frac{1}{d-1}\\operatorname{tr}\\,
    \\partial\\mathbf n/\\partial\\mathbf x` com ``jacfwd`` da normal (referência de teste)."""
    x, ndim = _check_points(x)

    def n_point(y: jax.Array) -> jax.Array:
        g = jax.grad(fn)(y)
        return g / safe_norm(g, delta)

    def point(y: jax.Array) -> jax.Array:
        return jnp.trace(jax.jacfwd(n_point)(y)) / (ndim - 1)

    return _map(point, x)  # type: ignore[return-value]


def eikonal_residual(fn: ScalarField, x: jax.Array, delta: float = DEFAULT_DELTA) -> jax.Array:
    """:math:`\\|\\nabla\\phi\\|_\\delta - 1` em cada ponto."""
    return safe_norm(gradient(fn, x), delta) - 1.0


# --------------------------------------------------------------------------- #
# Funcionais integrais (quadratura com pesos)
# --------------------------------------------------------------------------- #
def _weighted_sum(values: jax.Array, weights: jax.Array | float) -> jax.Array:
    return jnp.sum(values * weights)


def eikonal_loss(
    fn: ScalarField, points: jax.Array, weights: jax.Array | float, delta: float = DEFAULT_DELTA
) -> jax.Array:
    """:math:`\\int_\\Omega(\\|\\nabla\\phi\\|-1)^2 d\\mathbf x`.

    Termo :math:`\\beta_{\\mathrm{eik}}` da Eq. (geom_reg).
    """
    return _weighted_sum(eikonal_residual(fn, points, delta) ** 2, weights)


def perimeter(
    fn: ScalarField,
    points: jax.Array,
    weights: jax.Array | float,
    eps: float | jax.Array,
    delta: float = DEFAULT_DELTA,
) -> jax.Array:
    """:math:`\\int_\\Omega\\delta_\\varepsilon(\\phi)\\|\\nabla\\phi\\|d\\mathbf x \\approx |\\Gamma|`
    (perímetro em 2D, área de superfície em 3D) — termo :math:`\\beta_{\\mathrm{area}}`."""
    f = geometric_fields(fn, points, delta=delta, curvature=False)
    return _weighted_sum(interface_delta(f.phi, eps) * f.grad_norm, weights)


def willmore_energy(
    fn: ScalarField,
    points: jax.Array,
    weights: jax.Array | float,
    eps: float | jax.Array,
    delta: float = DEFAULT_DELTA,
) -> jax.Array:
    """:math:`\\int_\\Omega\\delta_\\varepsilon(\\phi)H^2d\\mathbf x` — termo :math:`\\beta_{\\mathrm{curv}}`.

    Nota: pela fórmula da coárea, este integrando aproxima :math:`\\int_\\Gamma H^2` somente
    quando :math:`\\|\\nabla\\phi\\| = 1` (mantido pelo termo Eikonal).
    """
    f = geometric_fields(fn, points, delta=delta, curvature=True)
    assert f.mean_curvature is not None
    return _weighted_sum(interface_delta(f.phi, eps) * f.mean_curvature**2, weights)


def enclosed_measure(
    fn: ScalarField, points: jax.Array, weights: jax.Array | float, eps: float | jax.Array
) -> jax.Array:
    """:math:`|\\Omega_s|_\\varepsilon = \\int_\\Omega H_\\varepsilon(-\\phi)d\\mathbf x`.

    Área (2D) / volume (3D) da fase ativa.
    """
    return _weighted_sum(heaviside(value(fn, points), eps), weights)


class GeometricRegularization(NamedTuple):
    total: jax.Array
    eikonal: jax.Array
    area: jax.Array
    curvature: jax.Array


def geometric_regularization(
    fn: ScalarField,
    points: jax.Array,
    weights: jax.Array | float,
    eps: float | jax.Array,
    *,
    beta_eik: float | jax.Array = 0.0,
    beta_area: float | jax.Array = 0.0,
    beta_curv: float | jax.Array = 0.0,
    compute_curvature: bool | None = None,
    delta: float = DEFAULT_DELTA,
) -> GeometricRegularization:
    """:math:`\\mathcal R_{\\mathrm{geom}}(\\phi_\\theta)` — Ref: Eq. (geom_reg).

    Avalia φ, ∇φ (e ∇²φ, se o termo de curvatura estiver ativo) uma única vez por ponto.
    ``compute_curvature=None`` infere a necessidade da Hessiana: ela é omitida apenas quando
    ``beta_curv`` é o escalar Python ``0`` (economiza o custo de segunda ordem).
    """
    if compute_curvature is None:
        compute_curvature = not (isinstance(beta_curv, (int, float)) and beta_curv == 0)
    f = geometric_fields(fn, points, delta=delta, curvature=compute_curvature)
    d_eps = interface_delta(f.phi, eps)
    eik = _weighted_sum((f.grad_norm - 1.0) ** 2, weights)
    area = _weighted_sum(d_eps * f.grad_norm, weights)
    if f.mean_curvature is not None:
        curv = _weighted_sum(d_eps * f.mean_curvature**2, weights)
    else:
        curv = jnp.zeros_like(area)
    total = beta_eik * eik + beta_area * area + beta_curv * curv
    return GeometricRegularization(total, eik, area, curv)


# --------------------------------------------------------------------------- #
# Diagnósticos (critério Eikonal restrito à banda tubular — ver docs/ERRATA.md)
# --------------------------------------------------------------------------- #
class EikonalDiagnostics(NamedTuple):
    band_max_deviation: jax.Array  # max | ‖∇φ‖ − 1 | em {|φ| < band}
    band_mean_deviation: jax.Array
    domain_fraction_within_tol: jax.Array  # fração de Ω com | ‖∇φ‖ − 1 | <= tol
    domain_max_deviation: jax.Array


def eikonal_diagnostics(
    fn: ScalarField, points: jax.Array, band: float, tol: float = 0.05
) -> EikonalDiagnostics:
    """Estatísticas de :math:`\\|\\nabla\\phi\\|` na banda :math:`\\{|\\phi| < b\\}` e em Ω.

    O critério "‖∇φ‖ ≈ 1 ± tol em todo o domínio" é impossível para φ diferenciável com
    região sólida limitada (no mínimo de φ, ∇φ = 0); por isso o aceite é avaliado na banda.
    """
    f = geometric_fields(fn, points, curvature=False)
    dev = jnp.abs(f.grad_norm - 1.0)
    in_band = jnp.abs(f.phi) < band
    n_band = jnp.maximum(jnp.sum(in_band), 1)
    band_max = jnp.max(jnp.where(in_band, dev, 0.0))
    band_mean = jnp.sum(jnp.where(in_band, dev, 0.0)) / n_band
    frac = jnp.mean((dev <= tol).astype(dev.dtype))
    return EikonalDiagnostics(band_max, band_mean, frac, jnp.max(dev))
