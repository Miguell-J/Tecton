"""Validação do ciclo V MAC e da sua aplicação no direto e no adjunto."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tecton.physics.adjoint import KrylovConfig, tree_dot
from tecton.physics.modules.fluid_brinkman import BrinkmanFlow
from tecton.utils.grid import Grid


@pytest.mark.parametrize("shape", [(16, 8), (8, 4, 8), (7, 5), (1, 4)])
def test_symmetric_positive_and_mac_stencil(shape: tuple[int, ...]) -> None:
    grid = Grid.uniform(len(shape), shape)
    mod = BrinkmanFlow(grid, viscosity=0.2, boundary_velocity=np.zeros_like, multigrid=True)
    rho = jax.random.uniform(jax.random.key(7), shape)
    state = mod.initial_state()
    mg = mod.preconditioner(rho, {}, None, state)

    def sample(seed):
        leaves, structure = jax.tree.flatten(state)
        keys = jax.random.split(jax.random.key(seed), len(leaves))
        return structure.unflatten(
            [jax.random.normal(k, v.shape) for k, v in zip(keys, leaves, strict=True)]
        )

    u, v = sample(1), sample(2)
    apply = jax.jit(lambda x: mg(x))
    np.testing.assert_allclose(tree_dot(u, apply(v)), tree_dot(apply(u), v), atol=1e-10)
    assert float(tree_dot(v, apply(v))) > 0
    alpha = mod._alpha_faces(rho, None)
    for a, cycle in enumerate(mg.cycles):
        correction = jnp.where(mod.face_mask[a], 0.0, v.velocity[a])
        interior = jnp.moveaxis(jnp.moveaxis(correction, a, 0)[1:-1], 0, a)
        expected = -mod.viscosity * mod._laplacian(correction, a) + alpha[a] * interior
        if interior.size:
            np.testing.assert_allclose(cycle._apply(0, interior), expected, atol=1e-10)


@pytest.mark.parametrize("convection", [False, True])
def test_flow_and_implicit_gradient(convection: bool) -> None:
    grid = Grid.uniform(2, (8, 4), 0.0, 1.0)

    def bc(x):
        return np.stack([x[..., 1], np.zeros_like(x[..., 0])], axis=-1)

    # os dois pré-condicionadores são comparados a 1e-8, mais apertado que o padrão (DR-0006)
    method = "gmres" if convection else "minres"
    krylov = KrylovConfig(method, maxiter=20000, restart=500, rtol=1e-10)
    rho = jnp.full(grid.shape, 0.15)
    direction = jax.random.normal(jax.random.key(3), grid.shape)
    powers = []
    for use_mg in (False, True):
        mod = BrinkmanFlow(
            grid,
            viscosity=0.2,
            boundary_velocity=bc,
            convection=convection,
            krylov=krylov,
            newton_rtol=1e-9,
            multigrid=use_mg,
        )

        def objective(density, mod=mod):
            state, _ = mod.solve(density)
            return mod.dissipated_power(state, density)

        state, info = mod.solve(rho)
        assert bool(info.converged)
        assert float(jnp.max(jnp.abs(mod.divergence(state)))) < 1e-7
        value, grad = jax.jit(jax.value_and_grad(objective))(rho)
        step = 1e-5
        fd = (objective(rho + step * direction) - objective(rho - step * direction)) / (2 * step)
        np.testing.assert_allclose(jnp.vdot(grad, direction), fd, rtol=1e-4)
        powers.append(value)
    np.testing.assert_allclose(*powers, rtol=1e-8)
