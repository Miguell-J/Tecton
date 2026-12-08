"""Validação analítica de gradiente, normal e curvatura média (2D/3D) — Fase 0.

Guardrail §4.1: ``mean_curvature`` contra :math:`\\phi = \\|\\mathbf x\\| - R` em 2D e 3D
(:math:`H = 1/R`), ``float64``, erro relativo :math:`< 10^{-5}`.

Além do caminho feliz, cobre: o fator :math:`1/(d-1)` (cilindro em 3D, :math:`H = 1/(2R)`),
toro (curvaturas principais distintas), elipse (φ não-SDF), invariantes geométricos
(reparametrização monótona, rotação, translação, escala), forma literal vs. identidade
da Hessiana, singularidades (:math:`\\nabla\\phi = 0`), valores extremos e ``float32``.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tecton.geom.differential import (
    DEFAULT_DELTA,
    eikonal_diagnostics,
    eikonal_loss,
    eikonal_residual,
    enclosed_measure,
    geometric_fields,
    geometric_regularization,
    gradient,
    hessian,
    mean_curvature,
    mean_curvature_divergence,
    normal,
    perimeter,
    safe_norm,
    willmore_energy,
)
from tecton.geom.sdf import NeuralSDF, sphere_sdf
from tecton.utils.grid import Grid

RTOL_GUARDRAIL = 1e-5


def _random_directions(key: jax.Array, n: int, ndim: int) -> jax.Array:
    v = jax.random.normal(key, (n, ndim))
    return v / jnp.linalg.norm(v, axis=-1, keepdims=True)


def _rel_err(a: jax.Array, b: jax.Array | float) -> float:
    b = jnp.asarray(b)
    return float(jnp.max(jnp.abs(a - b) / jnp.maximum(jnp.abs(b), 1e-300)))


def _random_rotation(key: jax.Array, ndim: int) -> jax.Array:
    q, r = jnp.linalg.qr(jax.random.normal(key, (ndim, ndim)))
    q = q * jnp.sign(jnp.diag(r))[None, :]
    return q.at[:, 0].multiply(jnp.sign(jnp.linalg.det(q)))


# --------------------------------------------------------------------------- #
# Guardrail §4.1 — círculo (2D) e esfera (3D)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("radius", [0.05, 0.5, 1.0, 7.0])
def test_mean_curvature_sphere_on_surface(ndim: int, radius: float) -> None:
    center = jnp.linspace(-0.3, 0.2, ndim)
    phi = sphere_sdf(center, radius)
    dirs = _random_directions(jax.random.PRNGKey(ndim), 64, ndim)
    x = center + radius * dirs
    h = mean_curvature(phi, x)
    assert h.dtype == jnp.float64
    assert _rel_err(h, 1.0 / radius) < RTOL_GUARDRAIL


@pytest.mark.parametrize("ndim", [2, 3])
def test_mean_curvature_sphere_level_sets(ndim: int) -> None:
    """Fora da interface, os conjuntos de nível de ‖x‖−R são esferas de raio r: H = 1/r."""
    phi = sphere_sdf(jnp.zeros(ndim), 0.5)
    r = jnp.linspace(0.05, 3.0, 40)
    dirs = _random_directions(jax.random.PRNGKey(11), 40, ndim)
    h = mean_curvature(phi, r[:, None] * dirs)
    assert _rel_err(h, 1.0 / r) < RTOL_GUARDRAIL


@pytest.mark.parametrize("ndim", [2, 3])
def test_divergence_form_matches_hessian_identity(ndim: int) -> None:
    """Forma literal ∇·(∇φ/‖∇φ‖_δ) (jacfwd) ≡ identidade tr(H)/s − gᵀHg/s³."""
    model = NeuralSDF(ndim, key=jax.random.PRNGKey(3), width=32, depth=2)
    x = jax.random.uniform(jax.random.PRNGKey(4), (50, ndim), minval=-1, maxval=1)
    h_id = mean_curvature(model, x)
    h_div = mean_curvature_divergence(model, x)
    np.testing.assert_allclose(h_id, h_div, rtol=1e-10, atol=1e-10)


def test_cylinder_3d_uses_d_minus_one_factor() -> None:
    """Cilindro em 3D: κ₁ = 1/R, κ₂ = 0 ⇒ H = 1/(2R). Detecta fator 1/(d−1) incorreto."""
    radius = 0.4

    def phi(x: jax.Array) -> jax.Array:
        return jnp.sqrt(x[0] ** 2 + x[1] ** 2) - radius

    t = jnp.linspace(0, 2 * jnp.pi, 30, endpoint=False)
    x = jnp.stack([radius * jnp.cos(t), radius * jnp.sin(t), jnp.linspace(-1, 1, 30)], -1)
    assert _rel_err(mean_curvature(phi, x), 1.0 / (2 * radius)) < RTOL_GUARDRAIL


@pytest.mark.parametrize("ndim", [2, 3])
def test_plane_has_zero_curvature(ndim: int) -> None:
    n = jnp.arange(1.0, ndim + 1.0)
    n = n / jnp.linalg.norm(n)

    def phi(x: jax.Array) -> jax.Array:
        return jnp.dot(n, x) - 0.1

    x = jax.random.normal(jax.random.PRNGKey(0), (20, ndim))
    assert float(jnp.max(jnp.abs(mean_curvature(phi, x)))) < 1e-14
    np.testing.assert_allclose(normal(phi, x), jnp.broadcast_to(n, x.shape), atol=1e-12)


def test_torus_mean_curvature() -> None:
    """Toro (R, r): H = (R + 2r cos v) / (2r (R + r cos v))."""
    big, small = 1.0, 0.3

    def phi(x: jax.Array) -> jax.Array:
        q = jnp.sqrt(x[0] ** 2 + x[1] ** 2) - big
        return jnp.sqrt(q**2 + x[2] ** 2) - small

    u = jnp.linspace(0, 2 * jnp.pi, 17)
    v = jnp.linspace(0.1, 2 * jnp.pi - 0.1, 17)
    uu, vv = jnp.meshgrid(u, v)
    uu, vv = uu.ravel(), vv.ravel()
    rad = big + small * jnp.cos(vv)
    x = jnp.stack([rad * jnp.cos(uu), rad * jnp.sin(uu), small * jnp.sin(vv)], -1)
    exact = (big + 2 * small * jnp.cos(vv)) / (2 * small * (big + small * jnp.cos(vv)))
    np.testing.assert_allclose(mean_curvature(phi, x), exact, rtol=RTOL_GUARDRAIL, atol=1e-12)


def test_ellipse_curvature_non_sdf_level_set() -> None:
    """φ = x²/a² + y²/b² − 1 (não é SDF): curvatura do conjunto de nível é geométrica,
    κ(t) = ab / (a² sin²t + b² cos²t)^{3/2}."""
    a, b = 1.3, 0.4

    def phi(x: jax.Array) -> jax.Array:
        return x[0] ** 2 / a**2 + x[1] ** 2 / b**2 - 1.0

    t = jnp.linspace(0, 2 * jnp.pi, 64, endpoint=False)
    x = jnp.stack([a * jnp.cos(t), b * jnp.sin(t)], -1)
    exact = a * b / (a**2 * jnp.sin(t) ** 2 + b**2 * jnp.cos(t) ** 2) ** 1.5
    np.testing.assert_allclose(mean_curvature(phi, x), exact, rtol=RTOL_GUARDRAIL)


# --------------------------------------------------------------------------- #
# Invariantes geométricos
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize(
    "reparam",
    [lambda s: s + s**3, lambda s: jnp.expm1(s), lambda s: 3.0 * jnp.arctan(s)],
    ids=["cubic", "expm1", "arctan"],
)
def test_curvature_invariant_under_monotone_reparametrization(ndim: int, reparam) -> None:  # type: ignore[no-untyped-def]
    """H depende só dos conjuntos de nível: H[f∘φ] = H[φ] para f' > 0."""
    model = NeuralSDF(ndim, key=jax.random.PRNGKey(7), width=32, depth=2)
    x = jax.random.uniform(jax.random.PRNGKey(8), (40, ndim), minval=-0.8, maxval=0.8)
    h0 = mean_curvature(model, x)
    h1 = mean_curvature(lambda y: reparam(model(y)), x)
    # tolerância relativa ao |∇φ| (o δ-regularizador introduz viés O(δ²/|∇φ|²))
    np.testing.assert_allclose(h1, h0, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("ndim", [2, 3])
def test_curvature_rotation_and_translation_invariance(ndim: int) -> None:
    model = NeuralSDF(ndim, key=jax.random.PRNGKey(9), width=32, depth=2)
    q = _random_rotation(jax.random.PRNGKey(10), ndim)
    shift = jnp.linspace(0.1, 0.3, ndim)

    def moved(y: jax.Array) -> jax.Array:
        return model(q.T @ (y - shift))

    x = jax.random.uniform(jax.random.PRNGKey(12), (30, ndim), minval=-0.7, maxval=0.7)
    y = x @ q.T + shift
    np.testing.assert_allclose(
        mean_curvature(moved, y), mean_curvature(model, x), rtol=1e-9, atol=1e-9
    )
    # a normal gira junto: n_moved(Qx + s) = Q n(x)
    np.testing.assert_allclose(normal(moved, y), normal(model, x) @ q.T, atol=1e-10)


@pytest.mark.parametrize("ndim", [2, 3])
def test_curvature_scaling_law(ndim: int) -> None:
    """φ_λ(x) = λ φ(x/λ) ⇒ H_λ(x) = H(x/λ)/λ."""
    model = NeuralSDF(ndim, key=jax.random.PRNGKey(13), width=32, depth=2)
    lam = 3.7
    x = jax.random.uniform(jax.random.PRNGKey(14), (30, ndim), minval=-0.7, maxval=0.7)
    h_scaled = mean_curvature(lambda y: lam * model(y / lam), lam * x)
    np.testing.assert_allclose(h_scaled, mean_curvature(model, x) / lam, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("ndim", [2, 3])
def test_normal_is_unit_outward_and_gradient_matches_fd(ndim: int) -> None:
    phi = sphere_sdf(jnp.zeros(ndim), 1.0)
    x = 1.0 * _random_directions(jax.random.PRNGKey(1), 25, ndim) * 0.7
    n = normal(phi, x)
    np.testing.assert_allclose(jnp.linalg.norm(n, axis=-1), 1.0, rtol=1e-11)
    np.testing.assert_allclose(n, x / jnp.linalg.norm(x, axis=-1, keepdims=True), atol=1e-11)

    model = NeuralSDF(ndim, key=jax.random.PRNGKey(2), width=32, depth=2)
    g = gradient(model, x)
    hstep = 1e-6
    fd = jnp.stack(
        [
            (jax.vmap(model)(x + hstep * e) - jax.vmap(model)(x - hstep * e)) / (2 * hstep)
            for e in jnp.eye(ndim)
        ],
        -1,
    )
    np.testing.assert_allclose(g, fd, rtol=1e-6, atol=1e-8)
    hs = hessian(model, x)
    np.testing.assert_allclose(hs, jnp.swapaxes(hs, -1, -2), atol=1e-12)  # simetria


# --------------------------------------------------------------------------- #
# Singularidades, valores extremos e precisão
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("ndim", [2, 3])
def test_vanishing_gradient_is_finite(ndim: int) -> None:
    """∇φ = 0 (φ = ‖x‖² − R² na origem): ‖·‖_δ evita divisão por zero.

    n = 0 e H = tr(∇²φ)/(δ(d−1)) = 2d/(δ(d−1)) — grande, porém finito (sem NaN/Inf).
    """

    def phi(x: jax.Array) -> jax.Array:
        return jnp.sum(x**2) - 0.25

    x0 = jnp.zeros((1, ndim))
    f = geometric_fields(phi, x0)
    assert f.mean_curvature is not None
    assert bool(jnp.all(jnp.isfinite(f.normal))) and bool(jnp.all(f.normal == 0))
    expected = 2.0 * ndim / (DEFAULT_DELTA * (ndim - 1))
    np.testing.assert_allclose(f.mean_curvature, expected, rtol=1e-10)
    # gradiente do funcional de curvatura também é finito
    g = jax.grad(lambda c: jnp.sum(mean_curvature(lambda y: phi(y) * c, x0 + 1e-3)))(1.0)
    assert bool(jnp.isfinite(g))


@pytest.mark.parametrize("ndim", [2, 3])
def test_constant_field_gives_zero_normal_and_curvature(ndim: int) -> None:
    f = geometric_fields(lambda x: jnp.asarray(0.3) + 0.0 * jnp.sum(x), jnp.ones((3, ndim)))
    assert f.mean_curvature is not None
    assert bool(jnp.all(f.normal == 0)) and bool(jnp.all(f.mean_curvature == 0))
    np.testing.assert_allclose(f.grad_norm, DEFAULT_DELTA)


@pytest.mark.parametrize("radius", [1e-4, 1e8])
def test_extreme_radii_relative_accuracy(radius: float) -> None:
    phi = sphere_sdf(jnp.zeros(3), radius)
    x = radius * _random_directions(jax.random.PRNGKey(5), 10, 3)
    assert _rel_err(mean_curvature(phi, x), 1.0 / radius) < RTOL_GUARDRAIL


def test_delta_regularization_bias_is_documented() -> None:
    """Quando ‖∇φ‖ ~ δ, a regularização domina: H_δ = H·‖g‖/s (viés previsto, sem NaN)."""
    scale = 1e-6  # ‖∇φ‖ = 1e-6 = δ  ⇒  s = √2·1e-6
    phi = sphere_sdf(jnp.zeros(2), 1.0)
    x = jnp.array([[1.0, 0.0]])
    h = mean_curvature(lambda y: scale * phi(y), x)
    np.testing.assert_allclose(h, 1.0 / math.sqrt(2.0), rtol=1e-8)


def test_nan_and_inf_inputs_propagate_without_masking() -> None:
    phi = sphere_sdf(jnp.zeros(2), 1.0)
    x = jnp.array([[jnp.nan, 0.0], [jnp.inf, 0.0]])
    h = mean_curvature(phi, x)
    assert not bool(jnp.any(jnp.isfinite(h)))  # entrada inválida não vira número "plausível"


def test_float32_precision_path() -> None:
    phi = sphere_sdf(jnp.zeros(2, dtype=jnp.float32), 0.5)
    x = (0.5 * _random_directions(jax.random.PRNGKey(6), 32, 2)).astype(jnp.float32)
    h = mean_curvature(phi, x)
    assert h.dtype == jnp.float32
    assert _rel_err(h.astype(jnp.float64), 2.0) < 1e-5


@pytest.mark.parametrize("bad_ndim", [1, 4])
def test_rejects_degenerate_dimensions(bad_ndim: int) -> None:
    with pytest.raises(ValueError, match="ndim"):
        mean_curvature(lambda x: jnp.sum(x), jnp.ones((3, bad_ndim)))


def test_operators_are_jittable_and_shape_generic() -> None:
    model = NeuralSDF(3, key=jax.random.PRNGKey(0), width=16, depth=1)
    x = jnp.zeros((2, 3, 4, 3))
    h = jax.jit(lambda p: mean_curvature(model, p))(x)
    assert h.shape == (2, 3, 4)
    assert gradient(model, x).shape == (2, 3, 4, 3)
    assert hessian(model, x).shape == (2, 3, 4, 3, 3)
    assert safe_norm(jnp.zeros(3)).shape == ()


# --------------------------------------------------------------------------- #
# Funcionais integrais da Eq. (geom_reg) em grade
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("ndim,n", [(2, 256), (3, 48)])
def test_integral_functionals_on_sphere(ndim: int, n: int) -> None:
    grid = Grid.uniform(ndim, n, -1.0, 1.0)
    pts, w = grid.quadrature()
    radius = 0.55
    phi = sphere_sdf(jnp.zeros(ndim), radius)
    eps = 1.5 * grid.min_spacing
    per = float(perimeter(phi, pts, w, eps))
    meas = float(enclosed_measure(phi, pts, w, eps))
    will = float(willmore_energy(phi, pts, w, eps))
    if ndim == 2:
        per_exact, meas_exact, will_exact = (
            2 * math.pi * radius,
            math.pi * radius**2,
            2 * math.pi / radius,
        )
        meas_exact += math.pi**3 * eps**2 / 3  # viés analítico O(ε²) da Heaviside suave
    else:
        # ∫δ_ε(t)·4π(R+t)²dt = 4πR² + 4π·Var(logística) = 4πR² + 4π·π²ε²/3 (viés O(ε²))
        per_exact = 4 * math.pi * radius**2 + 4 * math.pi * (math.pi**2 * eps**2 / 3)
        meas_exact = 4 / 3 * math.pi * radius**3 + 4 * math.pi * radius * (math.pi**2 * eps**2 / 3)
        will_exact = 4 * math.pi  # energia de Willmore da esfera é invariante à escala
    assert abs(per - per_exact) / per_exact < 2e-3
    assert abs(meas - meas_exact) / meas_exact < 2e-3
    assert abs(will - will_exact) / will_exact < 1e-2
    # SDF exata: perda Eikonal ≈ 0 (pontos da grade evitam o eixo medial na origem)
    assert float(eikonal_loss(phi, pts, w)) < 1e-12
    reg = geometric_regularization(phi, pts, w, eps, beta_eik=2.0, beta_area=3.0, beta_curv=0.5)
    np.testing.assert_allclose(
        reg.total, 2.0 * reg.eikonal + 3.0 * reg.area + 0.5 * reg.curvature, rtol=1e-12
    )
    np.testing.assert_allclose(reg.area, per, rtol=1e-12)
    np.testing.assert_allclose(reg.curvature, will, rtol=1e-12)


def test_geometric_regularization_skips_hessian_when_unused() -> None:
    phi = sphere_sdf(jnp.zeros(2), 0.5)
    pts, w = Grid.uniform(2, 16).quadrature()
    reg = geometric_regularization(phi, pts, w, 0.1, beta_eik=1.0, beta_area=1.0)
    assert float(reg.curvature) == 0.0


def test_eikonal_diagnostics_band_vs_domain() -> None:
    """SDF exata: desvio nulo na banda; o eixo medial (centro) fica fora da banda."""
    grid = Grid.uniform(2, 64)
    pts, _ = grid.quadrature()
    phi = sphere_sdf(jnp.zeros(2), 0.5)
    diag = eikonal_diagnostics(phi, pts, band=0.1)
    assert float(diag.band_max_deviation) < 1e-12
    assert float(diag.domain_fraction_within_tol) == 1.0
    np.testing.assert_allclose(eikonal_residual(phi, pts), 0.0, atol=1e-12)
