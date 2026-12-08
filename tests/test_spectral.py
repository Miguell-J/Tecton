"""Lacuna do grafo sólido, modos da grade física e sensibilidade do problema generalizado."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tecton.geom.spectral import reference_gap, relaxed_gap, solid_gap


@pytest.mark.parametrize("shape,h", [((9, 4), (0.2, 1.3)), ((7, 4, 3), (0.5, 0.2, 1.1))])
def test_full_grid_and_unit_scaling(shape, h):
    full = np.ones(shape)
    assert solid_gap(full, h) == pytest.approx(1.0)
    assert float(relaxed_gap(jnp.asarray(full), h)) == pytest.approx(1.0, abs=1e-7)
    assert solid_gap(full, tuple(2 * v for v in h)) == pytest.approx(1.0)
    assert reference_gap(shape, tuple(2 * v for v in h)) == pytest.approx(
        reference_gap(shape, h) / 4
    )


@pytest.mark.parametrize("shape", [(15, 7), (15, 7, 3)])
def test_gap_detects_islands_and_neck_width(shape):
    rho = np.zeros(shape)
    rho[:5] = rho[-5:] = 1
    h = (1.0,) * len(shape)
    exact, relaxed = [], []
    for width in (0, 1, 3):
        if rho.ndim == 3:
            rho[5:-5, 3 : 3 + width, :width] = 1
        else:
            rho[5:-5, 3 : 3 + width] = 1
        exact.append(solid_gap(rho, h))
        relaxed.append(float(relaxed_gap(jnp.asarray(rho), h)))
    assert exact[0] == 0 < exact[1] < exact[2]
    assert 0 < relaxed[0] < 0.01 * relaxed[1] < relaxed[1] < relaxed[2]


def test_threshold_and_degenerate_graph():
    h = (1.0, 1.0)
    for rho in [np.zeros((3, 3)), np.eye(3), np.array([[0.6, 0.5]]), np.ones((1, 2))]:
        expected = 1.0 if np.all(rho == 1) else 0.0
        assert solid_gap(rho, h) == pytest.approx(expected)
    assert solid_gap(np.ones((1, 1)), h) == 0.0
    with pytest.raises(ValueError):
        relaxed_gap(jnp.ones((1, 1)), h)


def test_simple_mode_directional_derivative_and_bridge():
    rho = np.ones((9, 3))
    rho[4] = 0.35
    density = jnp.asarray(rho)
    h = (0.7, 0.5)
    direction = np.random.default_rng(8).normal(size=rho.shape)
    value, grad = jax.jit(jax.value_and_grad(lambda x: relaxed_gap(x, h)))(density)
    step = 1e-5
    fd = (
        relaxed_gap(density + step * direction, h) - relaxed_gap(density - step * direction, h)
    ) / (2 * step)
    assert float(value) > 0
    assert float(jnp.vdot(grad, direction)) == pytest.approx(float(fd), rel=1e-6)
    assert np.all(np.asarray(grad)[4] > 0)
