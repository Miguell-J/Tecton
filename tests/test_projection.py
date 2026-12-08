"""Testes da projeção de fase (Eq. (heaviside), Eq. (delta)) e das máscaras de projeto."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tecton.geom.projection import (
    DesignMask,
    apply_design_mask,
    density,
    density_on_grid,
    heaviside,
    interface_delta,
    phase_measure,
    recommended_min_eps,
)
from tecton.geom.sdf import sphere_sdf
from tecton.utils.grid import Grid


def test_heaviside_matches_spec_formula_and_convention() -> None:
    phi = jnp.linspace(-3.0, 3.0, 101)
    eps = 0.37
    np.testing.assert_allclose(heaviside(phi, eps), 1.0 / (1.0 + jnp.exp(phi / eps)), rtol=1e-14)
    assert float(heaviside(0.0, eps)) == 0.5
    # convenção: φ<0 sólido (ρ→1), φ>0 complementar (ρ→0); monótona decrescente em φ
    # |φ/ε| = 100: 1 − ρ = σ(−100) ≈ 3.7e-44 (arredonda a 0 no lado sólido)
    assert float(1.0 - heaviside(-10.0, 0.1)) < 1e-40 and float(heaviside(10.0, 0.1)) < 1e-40
    assert bool(jnp.all(jnp.diff(heaviside(phi, eps)) < 0))


def test_delta_is_derivative_of_heaviside_and_equals_rho_one_minus_rho() -> None:
    """δ_ε(φ) = dH_ε/ds |_{s=−φ} = ρ(1−ρ)/ε (Eq. (delta))."""
    eps = 0.25
    phi = jnp.linspace(-2.0, 2.0, 81)
    d_ad = jax.vmap(jax.grad(lambda s: heaviside(-s, eps)))(-phi)
    rho = heaviside(phi, eps)
    np.testing.assert_allclose(
        interface_delta(phi, eps), d_ad, rtol=1e-12
    )  # ruído de arredondamento
    np.testing.assert_allclose(interface_delta(phi, eps), rho * (1 - rho) / eps, rtol=1e-12)
    assert math.isclose(float(interface_delta(0.0, eps)), 1 / (4 * eps), rel_tol=1e-15)
    # ∫ δ_ε = 1 (massa unitária)
    s = jnp.linspace(-40 * eps, 40 * eps, 200001)
    np.testing.assert_allclose(jnp.trapezoid(interface_delta(s, eps), s), 1.0, rtol=1e-9)


def test_delta_stable_form_avoids_catastrophic_cancellation() -> None:
    """Para |φ/ε| grande, ρ(1−ρ) ingênuo perde todos os dígitos (1−ρ arredonda a 0)."""
    eps = 1.0
    z = jnp.asarray(-40.0)  # ρ = σ(40) ≈ 1 − 4e-18 ⇒ 1−ρ == 0 em float64
    rho = heaviside(z, eps)
    assert float(rho * (1 - rho)) == 0.0  # forma ingênua falha
    np.testing.assert_allclose(interface_delta(z, eps), math.exp(-40.0), rtol=1e-12)
    z32 = jnp.asarray(-30.0, jnp.float32)
    np.testing.assert_allclose(float(interface_delta(z32, 1.0)), math.exp(-30.0), rtol=1e-5)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_extreme_inputs_saturate_without_nan(dtype: type) -> None:
    phi = jnp.asarray(
        [
            -jnp.inf,
            -1e300 if dtype == jnp.float64 else -1e30,
            0.0,
            1e300 if dtype == jnp.float64 else 1e30,
            jnp.inf,
        ],
        dtype=dtype,
    )
    rho = heaviside(phi, 1e-3)
    np.testing.assert_array_equal(np.asarray(rho), [1.0, 1.0, 0.5, 0.0, 0.0])
    d = interface_delta(phi, 1e-3)
    assert bool(jnp.all(jnp.isfinite(d)))
    np.testing.assert_array_equal(np.asarray(d)[[0, 1, 3, 4]], 0.0)
    g = jax.vmap(jax.grad(lambda p: heaviside(p, 1e-3)))(phi[1:-1])
    assert bool(jnp.all(jnp.isfinite(g)))  # sem overflow de exp no gradiente
    # NaN não é mascarado
    assert bool(jnp.isnan(heaviside(jnp.asarray(jnp.nan, dtype), 0.1)))


def test_underflow_regime_tiny_eps() -> None:
    """ε minúsculo (1e-300): saturação limpa, δ subnormal/zero sem NaN."""
    phi = jnp.asarray([-1e-3, 1e-3])
    np.testing.assert_array_equal(heaviside(phi, 1e-300), [1.0, 0.0])
    assert bool(jnp.all(jnp.isfinite(interface_delta(phi, 1e-300))))


@pytest.mark.parametrize("bad", [0.0, -1.0, math.inf, math.nan])
def test_invalid_eps_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="eps"):
        heaviside(jnp.zeros(3), bad)
    with pytest.raises(ValueError, match="eps"):
        interface_delta(jnp.zeros(3), bad)


def test_eps_can_be_traced_under_jit() -> None:
    f = jax.jit(lambda e: heaviside(jnp.asarray(0.1), e))
    np.testing.assert_allclose(f(0.5), 1 / (1 + math.exp(0.2)), rtol=1e-14)


@pytest.mark.parametrize("ndim", [2, 3])
def test_phase_measure_of_ball_converges(ndim: int) -> None:
    grid = Grid.uniform(ndim, 128 if ndim == 2 else 48)
    radius = 0.6
    eps = grid.min_spacing
    rho = density_on_grid(sphere_sdf(jnp.zeros(ndim), radius), grid, eps)
    assert rho.shape == grid.shape
    meas = float(phase_measure(rho, grid.cell_volume))
    # viés analítico O(ε²) da Heaviside logística (Var = π²ε²/3):
    # 2D: πR² + π³ε²/3 ; 3D: (4/3)πR³ + 4πR·π²ε²/3
    if ndim == 2:
        exact = math.pi * radius**2 + math.pi**3 * eps**2 / 3
    else:
        exact = 4 / 3 * math.pi * radius**3 + 4 * math.pi * radius * math.pi**2 * eps**2 / 3
    assert abs(meas - exact) / exact < 2e-3
    pts, w = grid.quadrature()
    np.testing.assert_allclose(
        phase_measure(density(sphere_sdf(jnp.zeros(ndim), radius), pts, eps), w), meas, rtol=1e-12
    )


def test_design_mask_application_and_zero_sensitivity() -> None:
    grid = Grid.uniform(2, 8)
    mask = DesignMask.from_predicates(
        grid, solid=lambda x: x[..., 0] < -0.5, void=lambda x: x[..., 0] > 0.5
    )
    rho = jnp.full(grid.shape, 0.3)
    out = apply_design_mask(rho, mask)
    np.testing.assert_array_equal(out[mask.solid], 1.0)
    np.testing.assert_array_equal(out[mask.void], 0.0)
    np.testing.assert_array_equal(out[mask.free], 0.3)
    g = jax.grad(lambda r: jnp.sum(apply_design_mask(r, mask) ** 2))(rho)
    np.testing.assert_array_equal(g[~mask.free], 0.0)
    np.testing.assert_allclose(g[mask.free], 0.6)
    assert apply_design_mask(rho, None) is rho


def test_design_mask_validation() -> None:
    a = np.zeros((4, 4), bool)
    a[0, 0] = True
    with pytest.raises(ValueError, match="simultaneamente"):
        DesignMask(a, a)
    with pytest.raises(ValueError, match="formas"):
        DesignMask(a, np.zeros((3, 4), bool))
    with pytest.raises(ValueError, match="incompatível"):
        apply_design_mask(jnp.zeros((5, 5)), DesignMask(a))


def test_recommended_min_eps() -> None:
    g = Grid((10, 20), (0.0, 0.0), (1.0, 1.0))
    assert recommended_min_eps(g) == 0.05
    with pytest.raises(ValueError):
        recommended_min_eps(g, factor=0.0)
