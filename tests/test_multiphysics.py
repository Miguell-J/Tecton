"""Orquestrador multifísico: consistência do acoplamento e balanços de energia/massa/força."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tecton.physics.adjoint import KrylovConfig
from tecton.physics.coupler import Coupling, MultiPhysics
from tecton.physics.materials import SIMP, Brinkman
from tecton.physics.modules.diffusion import Diffusion
from tecton.physics.modules.elasticity import LinearElasticity, nodal_point_load
from tecton.physics.modules.fluid_brinkman import BrinkmanFlow
from tecton.utils.grid import Grid

# Balanços conferidos a 1e-8 ou menos, mais apertados que o padrão de 1e-8 no resíduo (DR-0006)
TIGHT = KrylovConfig("cg", maxiter=5000, rtol=1e-10)


def _grid() -> Grid:
    return Grid((10, 5), (0.0, 0.0), (2.0, 1.0))


def _thermal(grid: Grid, krylov: KrylovConfig | None = None) -> Diffusion:
    return Diffusion(
        grid,
        dirichlet=lambda x: x[..., 0] < 1e-12,
        source=1.0,
        conductivity=SIMP(1e-2, 1.0),
        krylov=krylov,
    )


def _mech(
    grid: Grid, alpha_t: float = 0.05, krylov: KrylovConfig | None = None
) -> LinearElasticity:
    clamp = np.broadcast_to(
        np.isclose(grid.nodes_np()[..., 0], 0.0)[..., None], (*grid.node_shape, 2)
    )
    return LinearElasticity(
        grid,
        dirichlet=clamp,
        loads=nodal_point_load(grid, (2.0, 0.0), (0.0, -0.3)),
        youngs=SIMP(1e-2, 1.0),
        thermal_expansion=alpha_t,
        krylov=krylov,
    )


def _rho(grid: Grid) -> jax.Array:
    return 0.2 + 0.6 * jax.random.uniform(jax.random.PRNGKey(0), grid.shape)


def test_mode_detection_and_validation() -> None:
    grid = _grid()
    th, me = _thermal(grid), _mech(grid)
    one_way = [Coupling("thermal", "mech", "temperature", lambda t, r: t)]
    assert MultiPhysics({"thermal": th, "mech": me}, one_way).mode == "cascade"
    assert MultiPhysics({"mech": me, "thermal": th}, one_way).order == ("thermal", "mech")
    two_way = [
        *one_way,
        Coupling("mech", "thermal", "source", lambda d, r: me.strain_energy_density(d, r)),
    ]
    assert MultiPhysics({"thermal": th, "mech": me}, two_way).mode == "fixed_point"
    with pytest.raises(ValueError, match="cíclico"):
        MultiPhysics({"thermal": th, "mech": me}, two_way, mode="cascade")
    with pytest.raises(ValueError, match="não aceita"):
        MultiPhysics(
            {"thermal": th, "mech": me},
            [Coupling("mech", "thermal", "temperature", lambda d, r: d)],
        )
    with pytest.raises(ValueError, match="única fonte"):
        MultiPhysics({"thermal": th, "mech": me}, one_way * 2)
    with pytest.raises(ValueError, match="grade"):
        MultiPhysics({"thermal": th, "mech": _mech(Grid((5, 5), (0, 0), (1, 1)))}, one_way)
    with pytest.raises(ValueError, match="2 módulos"):
        MultiPhysics({"thermal": th}, [])
    with pytest.raises(ValueError):
        Coupling("a", "a", "x", lambda s, r: s)


def test_cascade_satisfies_monolithic_residual_and_energy_balance() -> None:
    grid = _grid()
    th, me = _thermal(grid, TIGHT), _mech(grid, krylov=TIGHT)
    system = MultiPhysics(
        {"thermal": th, "mech": me}, [Coupling("thermal", "mech", "temperature", lambda t, r: t)]
    )
    rho = _rho(grid)
    states, infos = system.solve(rho)
    assert all(bool(i.converged) for i in infos.values())
    norms = system.coupled_residual_norms(states, rho)
    assert max(norms.values()) < 1e-8, norms
    # balanço de energia térmica: Σ reações = −∫ q
    np.testing.assert_allclose(
        jnp.sum(th.reactions(states["thermal"], rho)), -grid.volume, rtol=1e-9
    )


@pytest.mark.parametrize("relaxation", [1.0, 0.6])
def test_fixed_point_converges_to_same_solution_for_any_relaxation(relaxation: float) -> None:
    grid = _grid()
    th, me = _thermal(grid), _mech(grid)
    gamma = 0.5
    couplings = [
        Coupling("thermal", "mech", "temperature", lambda t, r: t),
        Coupling("mech", "thermal", "source", lambda d, r: gamma * me.strain_energy_density(d, r)),
    ]
    rho = _rho(grid)
    system = MultiPhysics({"thermal": th, "mech": me}, couplings, relaxation=relaxation)
    states, infos = system.solve(rho)
    info = infos["thermal"]
    assert bool(info.converged) and int(info.newton_iterations) > 1  # houve iteração de acoplamento
    norms = system.coupled_residual_norms(states, rho)
    assert max(norms.values()) < 1e-7, norms
    ref = MultiPhysics({"thermal": th, "mech": me}, couplings, relaxation=1.0).solve(rho)[0]
    # parada do Gauss–Seidel: variação relativa ≤ 1e-9 ⇒ erro ≈ variação/(ω(1−contração))
    np.testing.assert_allclose(states["mech"], ref["mech"], rtol=1e-6, atol=1e-12)
    # energia: Σ reações térmicas = −(∫ q + ∫ γ w(u))
    w = gamma * me.strain_energy_density(states["mech"], rho)
    total_source = grid.volume + jnp.sum(w) * grid.cell_volume
    np.testing.assert_allclose(
        jnp.sum(th.reactions(states["thermal"], rho, {"source": w})), -total_source, rtol=1e-7
    )


def test_fluid_structure_force_balance_and_mass_conservation() -> None:
    grid = _grid()

    def bc(x: np.ndarray) -> np.ndarray:
        out = np.zeros(x.shape)
        out[..., 0] = 1.0
        return out

    fluid = BrinkmanFlow(
        grid,
        viscosity=0.2,
        boundary_velocity=bc,
        brinkman=Brinkman(200.0),
        krylov=KrylovConfig("minres", maxiter=20000, rtol=1e-10),
    )
    clamp = np.broadcast_to(
        np.isclose(grid.nodes_np()[..., 1], 0.0)[..., None], (*grid.node_shape, 2)
    )
    mech = LinearElasticity(grid, dirichlet=clamp, youngs=SIMP(1e-2, 1.0), krylov=TIGHT)
    system = MultiPhysics(
        {"fluid": fluid, "mech": mech},
        [Coupling("fluid", "mech", "body_force", lambda s, r: fluid.body_force_on_solid(s, r))],
    )
    rho = _rho(grid)
    states, _ = system.solve(rho)
    assert float(jnp.max(jnp.abs(fluid.divergence(states["fluid"])))) < 1e-9
    force = fluid.body_force_on_solid(states["fluid"], rho)
    reactions = mech.reactions(states["mech"], rho, {"body_force": force})
    transmitted = jnp.sum(force, axis=(0, 1)) * grid.cell_volume
    # a estrutura equilibra exatamente a força de corpo transmitida pelo fluido
    np.testing.assert_allclose(jnp.sum(reactions, axis=(0, 1)), -transmitted, rtol=1e-8)
    assert float(transmitted[0]) > 0  # arrasto no sentido do escoamento


def test_divergent_coupling_is_flagged_not_masked() -> None:
    """Realimentação não contrativa (thermal runaway): o ponto fixo diverge e o motor sinaliza
    (converged=False, estado envenenado com NaN) em vez de devolver um resultado plausível."""
    grid = Grid((8, 4), (0.0, 0.0), (2.0, 1.0))
    th = Diffusion(
        grid, dirichlet=lambda x: x[..., 0] < 1e-12, source=1.0, conductivity=SIMP(1e-2, 1.0, 3.0)
    )
    clamp = np.broadcast_to(
        np.isclose(grid.nodes_np()[..., 0], 0.0)[..., None], (*grid.node_shape, 2)
    )
    me = LinearElasticity(
        grid,
        dirichlet=clamp,
        loads=nodal_point_load(grid, (2.0, 0.0), (0.0, -0.3)),
        youngs=SIMP(1e-2, 1.0, 3.0),
        thermal_expansion=0.05,
    )
    system = MultiPhysics(
        {"thermal": th, "mech": me},
        [
            Coupling("thermal", "mech", "temperature", lambda t, r: t),
            Coupling(
                "mech", "thermal", "source", lambda d, r: 0.5 * me.strain_energy_density(d, r)
            ),
        ],
        relaxation=0.8,
    )
    rho = 0.15 + 0.7 * jax.random.uniform(jax.random.PRNGKey(57), grid.shape)
    states, infos = system.solve(rho)
    assert not bool(infos["mech"].converged)
    assert bool(jnp.all(jnp.isnan(states["mech"])))
