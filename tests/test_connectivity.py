"""Persistência de dimensão zero, adjacência por faces e gradientes por partes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.ndimage import label

from tecton.geom.connectivity import connectivity_metrics, connectivity_violation


@pytest.mark.parametrize("shape", [(8, 9), (5, 4, 6)])
def test_binary_fields_agree_with_face_connected_components(shape):
    rng = np.random.default_rng(2)
    masks = np.stack([rng.random(shape) < p for p in (0.0, 0.15, 0.4, 0.7, 1.0)])
    values, counts = jax.jit(jax.vmap(connectivity_metrics))(jnp.asarray(masks, dtype=float))
    np.testing.assert_array_equal(counts, [label(mask)[1] for mask in masks])
    for mask, value in zip(masks, values, strict=True):
        assert (float(value) == 0) == (label(mask)[1] == 1)


def test_ring_and_diagonal_contact():
    ring = np.ones((3, 3))
    ring[1, 1] = 0
    assert float(connectivity_violation(ring)) == 0
    assert float(connectivity_violation(jnp.eye(3))) > 0


def test_bridge_gradient_and_descent():
    # Dois picos acima de 0.5 e uma sela em 0.42, sem empates críticos.
    rho = jnp.array([[0.82, 0.7, 0.42, 0.73, 0.95]])
    value_grad = jax.jit(jax.value_and_grad(connectivity_violation))
    value, grad = value_grad(rho)
    assert float(value) == pytest.approx(0.10)
    assert float(grad[0, 2]) == pytest.approx(-1)
    direction = jnp.array([[0.03, -0.04, 0.27, 0.12, -0.18]])
    h = 1e-5
    fd = (
        connectivity_violation(rho + h * direction) - connectivity_violation(rho - h * direction)
    ) / (2 * h)
    assert float(jnp.vdot(grad, direction)) == pytest.approx(float(fd), rel=1e-8)
    for _ in range(3):
        rho = rho - 0.05 * value_grad(rho)[1]
    assert label(np.asarray(rho) > 0.5)[1] == 1
    assert float(value_grad(rho)[0]) == pytest.approx(0)


def test_empty_solid_and_threshold_ties():
    assert float(connectivity_violation(jnp.zeros((2, 2)))) == pytest.approx(0.52)
    rho = jnp.array([[1.0, 0.5, 1.0]])
    value, grad = jax.value_and_grad(connectivity_violation)(rho)
    assert float(value) > 0 and np.isfinite(grad).all()
    with pytest.raises(ValueError):
        connectivity_violation(jnp.ones(4))
    with pytest.raises(ValueError):
        connectivity_violation(rho, margin=0)
