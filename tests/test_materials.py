"""Leis de interpolação material (SPEC_MATH §3, item 1) e a correção de Brinkman (ERRATA E1)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tecton.physics.materials import (
    RAMP,
    SIMP,
    Brinkman,
    Constant,
    CutoffLinear,
    Linear,
    harmonic_mean,
)

RHO = jnp.linspace(0.0, 1.0, 101)


def test_simp_and_ramp_endpoints_monotonicity_and_formula() -> None:
    simp = SIMP(1e-3, 2.0, p=3.0)
    np.testing.assert_allclose(simp(RHO), 1e-3 + RHO**3 * (2.0 - 1e-3), rtol=1e-14)
    ramp = RAMP(1e-3, 2.0, q=8.0)
    np.testing.assert_allclose(
        ramp(RHO), 1e-3 + RHO / (1 + 8.0 * (1 - RHO)) * (2.0 - 1e-3), rtol=1e-14
    )
    for law in (simp, ramp):
        np.testing.assert_allclose([law(0.0), law(1.0)], [1e-3, 2.0], rtol=1e-14)
        assert bool(jnp.all(jnp.diff(law(RHO)) > 0))
        g = jax.vmap(jax.grad(lambda r, law=law: law(r)))(RHO[1:-1])
        assert bool(jnp.all(g > 0))


@pytest.mark.parametrize("cutoff", [0.1, 0.02])
def test_mass_law_joins_value_and_slope_at_the_cut(cutoff: float) -> None:
    """DR-0007, §4.2: linear acima do corte; abaixo, a massa some mais depressa do que a rigidez."""
    law = CutoffLinear(2.0, cutoff)
    slope = jax.vmap(jax.grad(lambda r: law(r)))
    gap = 1e-9
    around = jnp.array([cutoff * (1 - gap), cutoff * (1 + gap)])
    np.testing.assert_allclose(law(around), 2.0 * cutoff, rtol=1e-7)
    np.testing.assert_allclose(slope(around), 2.0, rtol=1e-6)
    np.testing.assert_allclose(law(jnp.array([0.0, 1.0])), [0.0, 2.0])
    np.testing.assert_allclose(slope(jnp.array([0.0])), 0.0)
    fine = jnp.linspace(0.0, 1.0, 2001)
    assert bool(jnp.all(jnp.diff(law(fine)) > 0))
    np.testing.assert_allclose(law(fine[fine > cutoff]), 2.0 * fine[fine > cutoff])
    if cutoff == 0.1:  # a forma escrita na decisão
        low = fine[fine <= cutoff]
        np.testing.assert_allclose(law(low), 2.0 * (6e5 * low**6 - 5e6 * low**7), rtol=1e-12)


def test_penalty_override_is_traced_and_not_differentiated() -> None:
    simp = SIMP(1e-2, 1.0, p=3.0)
    np.testing.assert_allclose(simp(0.5, penalty=1.0), 1e-2 + 0.5 * (1 - 1e-2))
    f = jax.jit(lambda r, p: simp(r, penalty=p))
    np.testing.assert_allclose(f(0.5, 2.0), 1e-2 + 0.25 * (1 - 1e-2))
    # ∂χ/∂p é bloqueado (hiperparâmetro de continuação) e sem NaN em ρ = 0 (log 0)
    gp = jax.grad(lambda p: simp(0.0, penalty=p))(3.0)
    assert float(gp) == 0.0


def test_density_is_clipped_against_out_of_range_inputs() -> None:
    simp = SIMP(1e-3, 1.0, p=2.5)
    out = simp(jnp.array([-0.5, 1.5]))
    np.testing.assert_allclose(out, [1e-3, 1.0])
    assert bool(jnp.all(jnp.isfinite(out)))


@pytest.mark.parametrize(
    "ctor",
    [
        lambda: SIMP(0.0, 1.0),
        lambda: SIMP(-1.0, 1.0),
        lambda: SIMP(1.0, 1.0),
        lambda: SIMP(1e-3, 1.0, p=0.5),
        lambda: RAMP(0.0, 1.0),
        lambda: RAMP(1e-3, 1.0, q=-1.0),
        lambda: SIMP(float("nan"), 1.0),
        lambda: CutoffLinear(1.0, 0.0),
        lambda: CutoffLinear(1.0, 1.0),
        lambda: Brinkman(-1.0),
        lambda: Brinkman(1.0, q=-0.1),
        lambda: Brinkman(1.0, q=0.0, normalized=False),
    ],
)
def test_invalid_laws_rejected(ctor) -> None:  # type: ignore[no-untyped-def]
    """Contraste finito (χ_min > 0, guardrail §3.3) e parâmetros admissíveis."""
    with pytest.raises(ValueError):
        ctor()


@pytest.mark.parametrize("q", [0.0, 0.5, 1.0, 10.0])
def test_brinkman_corrected_law_properties(q: float) -> None:
    """Contrapartes numéricas dos teoremas Lean (Brinkman.*)."""
    a_max = 2.5e4
    law = Brinkman(a_max, q=q)
    vals = law(RHO)
    np.testing.assert_allclose([vals[0], vals[-1]], [0.0, a_max], rtol=1e-14)  # alphaCorr_zero/one
    assert bool(jnp.all(jnp.diff(vals) > 0))  # alphaCorr_strictMonoOn
    assert bool(jnp.all((vals >= 0) & (vals <= a_max)))  # alphaCorr_mem_Icc
    # alphaCorr_eq_ramp: igual à RAMP com χ_min = 0 (a RAMP desta classe exige χ_min > 0, logo compara-se a fórmula)
    np.testing.assert_allclose(vals, RHO / (1 + q * (1 - RHO)) * a_max, rtol=1e-14)
    if q > 0:
        spec = Brinkman(a_max, q=q, normalized=False)
        np.testing.assert_allclose(spec(RHO), q * vals, rtol=1e-14)  # alphaCorr_eq_alphaSpec_div
        np.testing.assert_allclose(spec(1.0), q * a_max, rtol=1e-14)  # alphaSpec_one


def test_source_laws_and_harmonic_mean() -> None:
    np.testing.assert_allclose(Linear(0.0, 3.0)(RHO), 3.0 * RHO)
    np.testing.assert_allclose(
        Linear(1.0, -1.0)(0.5), 0.0, atol=1e-15
    )  # sem exigência de positividade
    c = Constant(2.0)(jnp.zeros((3, 4)))
    assert c.shape == (3, 4) and bool(jnp.all(c == 2.0))
    np.testing.assert_allclose(harmonic_mean(1.0, 3.0), 1.5)
    np.testing.assert_allclose(harmonic_mean(0.0, 0.0), 0.0)
    assert bool(jnp.isfinite(jax.grad(lambda a: harmonic_mean(a, 0.0))(0.0)))


def test_float32_preserved() -> None:
    r = jnp.linspace(0, 1, 5, dtype=jnp.float32)
    assert SIMP(1e-3, 1.0)(r).dtype == jnp.float32
    assert Brinkman(1e3)(r).dtype == jnp.float32
