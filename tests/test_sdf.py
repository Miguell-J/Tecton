"""Testes da Neural SDF (Fourier Features / SIREN) e das SDFs analíticas."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tecton.geom.differential import eikonal_diagnostics, geometric_fields, gradient, hessian
from tecton.geom.sdf import (
    FourierFeatures,
    NeuralSDF,
    box_sdf,
    complement,
    evaluate,
    fit_sdf,
    intersection,
    sphere_sdf,
    union,
)
from tecton.utils.grid import Grid


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("architecture", ["fourier", "siren"])
def test_neural_sdf_shapes_dtypes_and_smoothness(ndim: int, architecture: str) -> None:
    model = NeuralSDF(ndim, key=jax.random.PRNGKey(0), width=24, depth=2, architecture=architecture)  # type: ignore[arg-type]
    assert model(jnp.zeros(ndim)).shape == ()
    x = jax.random.uniform(jax.random.PRNGKey(1), (3, 5, ndim), minval=-1, maxval=1)
    assert evaluate(model, x).shape == (3, 5)
    hs = hessian(model, x)
    assert bool(jnp.all(jnp.isfinite(hs)))
    assert float(jnp.max(jnp.abs(hs))) > 0  # C²: Hessiana não-trivial (ReLU teria H ≡ 0)
    m32 = NeuralSDF(
        ndim,
        key=jax.random.PRNGKey(0),
        width=8,
        depth=1,
        dtype=jnp.float32,
        architecture=architecture,
    )  # type: ignore[arg-type]
    assert m32(jnp.zeros(ndim, jnp.float32)).dtype == jnp.float32


def test_fourier_frequencies_are_frozen() -> None:
    model = NeuralSDF(2, key=jax.random.PRNGKey(0), width=8, depth=1)
    grads = eqx.filter_grad(lambda m: jnp.sum(evaluate(m, jnp.ones((4, 2)))))(model)
    assert grads.encoding is not None
    np.testing.assert_array_equal(grads.encoding.frequencies, 0.0)
    np.testing.assert_array_equal(grads.center, 0.0)
    assert float(jnp.max(jnp.abs(grads.layers[0].weight))) > 0


def test_deterministic_initialization() -> None:
    a = NeuralSDF(3, key=jax.random.PRNGKey(5), width=8, depth=2)
    b = NeuralSDF(3, key=jax.random.PRNGKey(5), width=8, depth=2)
    x = jnp.ones((2, 3)) * 0.3
    np.testing.assert_array_equal(evaluate(a, x), evaluate(b, x))


def test_fourier_features_encoding() -> None:
    ff = FourierFeatures(2, 3, 1.0, key=jax.random.PRNGKey(0))
    x = jnp.array([0.2, -0.4])
    out = ff(x)
    proj = 2 * jnp.pi * ff.frequencies @ x
    np.testing.assert_allclose(out, jnp.concatenate([jnp.sin(proj), jnp.cos(proj)]))
    assert ff.out_size == 6
    with pytest.raises(ValueError):
        FourierFeatures(2, 0, 1.0, key=jax.random.PRNGKey(0))
    with pytest.raises(ValueError):
        FourierFeatures(2, 4, -1.0, key=jax.random.PRNGKey(0))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ndim": 1},
        {"ndim": 4},
        {"ndim": 2, "width": 0},
        {"ndim": 2, "activation": "relu"},
        {"ndim": 2, "architecture": "mlp"},
        {"ndim": 2, "domain": ((0, 0), (0, 1))},
    ],
)
def test_invalid_configurations(kwargs: dict) -> None:  # type: ignore[type-arg]
    with pytest.raises(ValueError):
        NeuralSDF(key=jax.random.PRNGKey(0), **kwargs)


def test_wrong_point_shape_rejected() -> None:
    model = NeuralSDF(2, key=jax.random.PRNGKey(0), width=8, depth=1)
    with pytest.raises(ValueError, match="forma"):
        model(jnp.zeros(3))


@pytest.mark.parametrize("ndim", [2, 3])
def test_box_sdf_exact_values(ndim: int) -> None:
    half = jnp.asarray((0.5, 0.25, 0.4)[:ndim])
    box = box_sdf(jnp.zeros(ndim), half)
    assert np.isclose(float(box(jnp.zeros(ndim))), -float(jnp.min(half)))
    e0 = jnp.zeros(ndim).at[0].set(1.0)
    assert np.isclose(float(box(0.8 * e0)), 0.3)  # fora, ao longo do eixo
    corner = half + 0.1
    assert np.isclose(float(box(corner)), 0.1 * np.sqrt(ndim))  # região do vértice
    rounded = box_sdf(jnp.zeros(ndim), half, rounding=0.1)
    assert np.isclose(float(rounded(0.8 * e0)), 0.3)
    # |∇φ| = 1 fora do eixo medial e gradiente finito também no interior (sem NaN)
    x = jax.random.uniform(jax.random.PRNGKey(0), (200, ndim), minval=-1, maxval=1)
    g = gradient(box, x)
    assert bool(jnp.all(jnp.isfinite(g)))
    far_from_axis = jnp.abs(evaluate(box, x)) > 1e-9
    np.testing.assert_allclose(jnp.linalg.norm(g, axis=-1)[far_from_axis], 1.0, atol=1e-12)


def test_boolean_operations() -> None:
    a = sphere_sdf(jnp.array([-0.3, 0.0]), 0.4)
    b = sphere_sdf(jnp.array([0.3, 0.0]), 0.4)
    x = jnp.array([[-0.3, 0.0], [0.0, 0.0], [0.3, 0.0], [0.0, 0.9]])
    u, i = evaluate(union(a, b), x), evaluate(intersection(a, b), x)
    np.testing.assert_allclose(u, jnp.minimum(evaluate(a, x), evaluate(b, x)))
    np.testing.assert_allclose(i, jnp.maximum(evaluate(a, x), evaluate(b, x)))
    np.testing.assert_allclose(evaluate(complement(a), x), -evaluate(a, x))
    with pytest.raises(ValueError):
        union()
    with pytest.raises(ValueError):
        sphere_sdf(jnp.zeros(2), 0.0)
    with pytest.raises(ValueError):
        box_sdf(jnp.zeros(2), jnp.array([0.1, 0.1]), rounding=0.2)


@pytest.mark.parametrize("ndim", [2, 3])
def test_fit_sdf_recovers_sphere_and_band_eikonal(ndim: int) -> None:
    grid = Grid.uniform(ndim, 48 if ndim == 2 else 20)
    pts, _ = grid.quadrature()
    target = sphere_sdf(jnp.zeros(ndim), 0.5)
    model = NeuralSDF(ndim, key=jax.random.PRNGKey(0), width=48, depth=2, frequency_scale=0.5)
    model, loss = fit_sdf(model, target, pts, steps=800, band=0.15)
    assert float(loss) < 5e-3
    f = geometric_fields(model, pts, curvature=False)
    band = jnp.abs(evaluate(target, pts)) < 0.15
    err = jnp.abs(f.phi - evaluate(target, pts))
    assert float(jnp.max(jnp.where(band, err, 0.0))) < 0.02
    diag = eikonal_diagnostics(model, pts, band=0.1)
    assert float(diag.band_max_deviation) < 0.1
