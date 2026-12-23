"""Gradiente adjunto vs. diferenças finitas centrais em ``float64`` (guardrail §4.2).

Para cada ``PhysicsModule`` (e, nas fases seguintes, cada acoplamento do ``coupler.py``):
compara-se :math:`dJ/d\\rho` obtido pelo método adjunto (``custom_vjp``) com diferenças finitas
centrais em **≥ 10 células aleatórias**, exigindo erro relativo :math:`< 10^{-4}` (módulo
isolado) e :math:`< 10^{-3}` (acoplado).

O gradiente é calculado com a tolerância padrão dos solves, que é a dos estudos. A referência não
pode ser: a diferença central divide o erro de cada solve pelo passo (:math:`10^{-8}/10^{-6}`), e a
referência ficaria menos precisa do que aquilo que ela julga. Por isso as diferenças finitas usam
solves mais apertados (:func:`reference_solves`); medição em
``changes/0012-solver-tolerance/evidence/gradient-reference.md``.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from typing import Any
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tecton.physics.adjoint import KrylovConfig, SolverConfig
from tecton.physics.coupler import Coupling, MultiPhysics
from tecton.physics.eigen import EigenConfig
from tecton.physics.materials import SIMP, Brinkman, Linear
from tecton.physics.modules.damped_response import DampedResponse, ProportionalDamping
from tecton.physics.modules.diffusion import Diffusion
from tecton.physics.modules.elasticity import LinearElasticity, nodal_point_load
from tecton.physics.modules.fluid_brinkman import BrinkmanFlow
from tecton.physics.modules.harmonic_response import HarmonicResponse
from tecton.physics.modules.structural_dynamics import StructuralDynamics, box_mass
from tecton.physics.modules.transfers import buoyancy_force, lorentz_force
from tecton.utils import fem
from tecton.utils.grid import Grid

assert jax.config.jax_enable_x64, "os testes de gradiente exigem float64 (conftest)"

RTOL_MODULE = 1e-4
RTOL_COUPLED = 1e-3
N_CELLS = 12


@contextlib.contextmanager
def reference_solves() -> Iterator[None]:
    """Solves da referência: Krylov a 1e-12 e Newton a 1e-9. Só troca os padrões do dtype; um
    módulo construído com tolerância explícita a mantém."""

    def krylov(self: KrylovConfig, dtype: Any) -> tuple[float, float]:
        return (1e-12 if self.rtol is None else self.rtol), self.atol

    def newton(self: SolverConfig, dtype: Any) -> tuple[float, float]:
        return (1e-9 if self.newton_rtol is None else self.newton_rtol), self.newton_atol

    jax.clear_caches()
    try:
        with (
            mock.patch.object(KrylovConfig, "tolerances", krylov),
            mock.patch.object(SolverConfig, "newton_tolerances", newton),
        ):
            yield
    finally:
        jax.clear_caches()


def check_gradient_fd(
    objective: Callable[[jax.Array], jax.Array],
    rho: jax.Array,
    *,
    key: int,
    rtol: float,
    n_cells: int = N_CELLS,
    step: float = 1e-6,
) -> tuple[float, np.ndarray]:
    """Compara ``jax.grad(objective)``, nas tolerâncias padrão, com DF centrais de solves apertados
    em ``n_cells`` células aleatórias.

    O erro relativo de cada célula é :math:`|g_{adj} - g_{fd}| / \\max(|g_{fd}|, 10^{-3}\\|g\\|_\\infty)`
    (o piso evita divisão por sensibilidades praticamente nulas).
    """
    grad = jax.jit(jax.grad(objective))(rho)
    assert grad.shape == rho.shape and bool(jnp.all(jnp.isfinite(grad)))
    flat = np.random.default_rng(key).choice(rho.size, size=n_cells, replace=False)
    scale = float(jnp.max(jnp.abs(grad)))
    errs = []
    with reference_solves():
        f = jax.jit(objective)
        for i in flat:
            idx = np.unravel_index(i, rho.shape)
            e = jnp.zeros_like(rho).at[idx].set(step)
            fd = (float(f(rho + e)) - float(f(rho - e))) / (2 * step)
            ad = float(grad[idx])
            errs.append(abs(ad - fd) / max(abs(fd), 1e-3 * scale))
    worst = float(np.max(errs))
    assert worst < rtol, f"erro relativo máximo {worst:.3e} >= {rtol:.0e}"
    return worst, np.asarray(errs)


def _rho(grid: Grid, key: int) -> jax.Array:
    return 0.15 + 0.7 * jax.random.uniform(jax.random.PRNGKey(key), grid.shape)


# --------------------------------------------------------------------------- #
# Fase 1 — Difusão
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("ndim,n", [(2, 12), (3, 5)])
def test_diffusion_compliance_gradient(ndim: int, n: int) -> None:
    grid = Grid.uniform(ndim, n, 0.0, 1.0)
    mod = Diffusion(
        grid,
        dirichlet=lambda x: (x[..., 0] < 1e-12) & (x[..., 1] < 0.5),
        source=Linear(0.5, 1.0),
        conductivity=SIMP(1e-3, 1.0, 3.0),
    )

    def objective(rho: jax.Array) -> jax.Array:
        temp, _ = mod.solve(rho)
        return mod.compliance(temp, rho)

    check_gradient_fd(objective, _rho(grid, ndim), key=ndim, rtol=RTOL_MODULE)


def test_diffusion_non_self_adjoint_objective_gradient() -> None:
    """Objetivo não auto-adjunto (p-norma da temperatura + média) com Dirichlet não homogêneo."""
    grid = Grid.uniform(2, 14, 0.0, 1.0)
    mod = Diffusion(
        grid,
        dirichlet=lambda x: x[..., 0] < 1e-12,
        dirichlet_value=0.3,
        source=1.0,
        conductivity=SIMP(1e-2, 1.0, 3.0),
    )

    def objective(rho: jax.Array) -> jax.Array:
        temp, _ = mod.solve(rho, penalty=2.5)
        return mod.max_value(temp, 8.0) + 0.5 * mod.mean_value(temp)

    check_gradient_fd(objective, _rho(grid, 7), key=7, rtol=RTOL_MODULE)


def test_diffusion_advection_gradient_nonsymmetric_adjoint() -> None:
    """Operador não simétrico (advecção): adjunto via BiCGSTAB no sistema transposto (vjp)."""
    grid = Grid.uniform(2, 12, 0.0, 1.0)
    mod = Diffusion(
        grid, dirichlet=lambda x: x[..., 0] < 1e-12, source=1.0, conductivity=SIMP(1e-2, 1.0)
    )
    xc = grid.cell_centers()
    w = jnp.stack([2.0 + jnp.sin(3 * xc[..., 1]), 0.5 * jnp.cos(2 * xc[..., 0])], axis=-1)

    def objective(rho: jax.Array) -> jax.Array:
        temp, _ = mod.solve(rho, {"advection_velocity": w})
        return jnp.sum(temp**2) * grid.cell_volume

    check_gradient_fd(objective, _rho(grid, 11), key=11, rtol=RTOL_MODULE)


def test_diffusion_gradient_wrt_coupled_source_field() -> None:
    """A derivada flui também para o campo acoplado (entrada de outro módulo)."""
    grid = Grid.uniform(2, 10, 0.0, 1.0)
    mod = Diffusion(grid, dirichlet=grid.boundary_node_mask(), conductivity=SIMP(1e-2, 1.0))
    rho = _rho(grid, 3)

    def objective(src: jax.Array) -> jax.Array:
        temp, _ = mod.solve(rho, {"source": src})
        return mod.max_value(temp, 6.0)

    src0 = 1.0 + jax.random.uniform(jax.random.PRNGKey(4), grid.shape)
    check_gradient_fd(objective, src0, key=5, rtol=RTOL_MODULE)


# --------------------------------------------------------------------------- #
# Fase 2 — Elasticidade linear
# --------------------------------------------------------------------------- #
def _cantilever(ndim: int, n: tuple[int, ...]) -> LinearElasticity:
    upper = (2.0, 1.0, 1.0)[:ndim]
    grid = Grid(n, (0.0,) * ndim, upper)
    clamp = np.broadcast_to(
        np.isclose(grid.nodes_np()[..., 0], 0.0)[..., None], (*grid.node_shape, ndim)
    )
    tip = nodal_point_load(grid, (2.0, 0.0, 0.5)[:ndim], (0.0, -1.0, 0.0)[:ndim])
    return LinearElasticity(
        grid, dirichlet=clamp, loads=tip, youngs=SIMP(1e-3, 1.0, 3.0), poisson=0.3
    )


@pytest.mark.parametrize("ndim,n", [(2, (12, 6)), (3, (6, 3, 3))])
def test_elasticity_compliance_gradient(ndim: int, n: tuple[int, ...]) -> None:
    mod = _cantilever(ndim, n)

    def objective(rho: jax.Array) -> jax.Array:
        disp, _ = mod.solve(rho)
        return mod.compliance(disp, rho)

    check_gradient_fd(objective, _rho(mod.grid, 20 + ndim), key=20 + ndim, rtol=RTOL_MODULE)


def test_elasticity_stress_pnorm_and_design_dependent_thermal_load() -> None:
    """Objetivo de tensão (p-norma de von Mises) com carga térmica dependente do projeto."""
    grid = Grid((10, 5), (0.0, 0.0), (2.0, 1.0))
    clamp = np.broadcast_to(
        np.isclose(grid.nodes_np()[..., 0], 0.0)[..., None], (*grid.node_shape, 2)
    )
    mod = LinearElasticity(
        grid,
        dirichlet=clamp,
        loads=nodal_point_load(grid, (2.0, 0.0), (0.0, -0.5)),
        youngs=SIMP(1e-3, 1.0),
        thermal_expansion=1e-2,
        reference_temperature=0.0,
    )
    temp = 1.0 + grid.nodes()[..., 0] ** 2

    def objective(rho: jax.Array) -> jax.Array:
        disp, _ = mod.solve(rho, {"temperature": temp}, penalty=3.0)
        return mod.stress_pnorm(
            disp, rho, exponent=6.0, coupled={"temperature": temp}
        ) + mod.compliance(disp, rho, {"temperature": temp}, penalty=3.0)

    check_gradient_fd(objective, _rho(grid, 31), key=31, rtol=RTOL_MODULE)


def test_elasticity_gradient_wrt_coupled_temperature() -> None:
    grid = Grid((8, 4), (0.0, 0.0), (2.0, 1.0))
    clamp = np.broadcast_to(
        np.isclose(grid.nodes_np()[..., 0], 0.0)[..., None], (*grid.node_shape, 2)
    )
    mod = LinearElasticity(grid, dirichlet=clamp, youngs=SIMP(1e-2, 1.0), thermal_expansion=5e-2)
    rho = _rho(grid, 33)

    def objective(temp: jax.Array) -> jax.Array:
        disp, _ = mod.solve(rho, {"temperature": temp})
        return jnp.sum(disp**2)

    temp0 = jax.random.uniform(jax.random.PRNGKey(34), grid.node_shape)
    check_gradient_fd(objective, temp0, key=35, rtol=RTOL_MODULE)


# --------------------------------------------------------------------------- #
# Dinâmica estrutural: frequência agregada (DR-0007). O passo é maior do que o dos módulos com
# solve linear: o erro de um autovalor é quadrático no resíduo, mas o seu arredondamento, cerca de
# 1e-13 relativo, seria dividido pelo passo.
# --------------------------------------------------------------------------- #
def _aggregate(dyn: StructuralDynamics, penalty: float) -> Callable[[jax.Array], jax.Array]:
    return lambda rho: dyn.aggregate_frequency(dyn.solve(rho, penalty))


@pytest.mark.parametrize("n", [(8, 4), (6, 4, 4)])
def test_modal_gradient_with_separate_frequencies(n: tuple[int, ...]) -> None:
    """Projeto sem simetria, com massa fixa e células dos dois lados do corte da massa."""
    elastic = _cantilever(len(n), n)
    grid = elastic.grid
    tip = tuple(np.array(grid.upper) * np.array((1.0, 0.0, 0.5)[: grid.ndim]))
    mass = box_mass(grid, tip, tip, 0.1)
    dyn = StructuralDynamics(elastic, fixed_mass=mass, eigen=EigenConfig(modes=4, max_modes=8))
    rho = _rho(grid, 71).at[: n[0] // 2, 0].multiply(0.1)
    result = dyn.solve(rho, 3.0)
    assert bool(result.info.converged) and float(jnp.min(rho)) < 0.1
    check_gradient_fd(_aggregate(dyn, 3.0), rho, key=71, rtol=RTOL_MODULE, step=1e-5)


def test_modal_gradient_with_a_double_lowest_frequency() -> None:
    """Seção quadrada: a menor frequência é dupla, e perturbar uma célula separa o par."""
    grid = Grid((12, 4, 4), (0.0,) * 3, (3.0, 1.0, 1.0))
    clamp = np.broadcast_to(
        np.isclose(grid.nodes_np()[..., 0], 0.0)[..., None], (*grid.node_shape, 3)
    )
    dyn = StructuralDynamics(
        LinearElasticity(grid, dirichlet=clamp), eigen=EigenConfig(modes=4, max_modes=8)
    )
    rho = jnp.full(grid.shape, 0.7)
    mu = dyn.solve(rho, 3.0).inverse_squares
    np.testing.assert_allclose(mu[1], mu[0], rtol=1e-10)
    check_gradient_fd(_aggregate(dyn, 3.0), rho, key=72, rtol=RTOL_MODULE, step=1e-5)


@pytest.mark.parametrize("n", [(8, 4), (6, 4, 4)])
@pytest.mark.parametrize("between", [False, True], ids=["abaixo", "entre-1-e-2"])
def test_harmonic_response_gradient(n: tuple[int, ...], between: bool) -> None:
    """Abaixo da primeira ressonância e entre a primeira e a segunda, onde o operador é indefinido."""
    dyn = StructuralDynamics(_cantilever(len(n), n), eigen=EigenConfig(modes=4, max_modes=8))
    response = HarmonicResponse(dyn)
    rho = _rho(dyn.grid, 81).at[: n[0] // 2, 0].multiply(0.1)
    modal = dyn.solve(rho, 3.0)
    first, second = 1.0 / modal.inverse_squares[:2]
    omega = jnp.sqrt(0.5 * (first + second) if between else 0.5 * first)
    assert bool(response.resonance(modal, omega).safe)

    def objective(r: jax.Array) -> jax.Array:
        u, _ = response.solve(r, {"angular_frequency": omega}, penalty=3.0)
        return response.mean_square(u) + 0.1 * response.dynamic_compliance(u)

    check_gradient_fd(objective, rho, key=81, rtol=RTOL_MODULE)


@pytest.mark.parametrize("n", [(8, 4), (6, 4, 4)])
@pytest.mark.parametrize("at", [0.7, 1.0], ids=["abaixo", "na-ressonancia"])
def test_damped_response_gradient(n: tuple[int, ...], at: float) -> None:
    """Abaixo da primeira ressonância e nela, com 2 % de amortecimento (DR-0009, §8).

    Passo 1e-5: na ressonância a amplitude é tão grande que os solves da referência não alcançam
    1e-12, e com 1e-6 o arredondamento de uma avaliação chega a 2e-3 do gradiente. Medida com
    passos de 1e-3 a 1e-7 em changes/0021-damped-response/evidence/gradient.md."""
    dyn = StructuralDynamics(_cantilever(len(n), n), eigen=EigenConfig(modes=4, max_modes=8))
    rho = _rho(dyn.grid, 83).at[: n[0] // 2, 0].multiply(0.1)
    frequencies = dyn.frequencies(dyn.solve(rho, 3.0))
    damping = ProportionalDamping.from_ratio(0.02, float(frequencies[0]), float(frequencies[3]))
    response = DampedResponse(HarmonicResponse(dyn), damping)
    omega = at * frequencies[0]

    def objective(r: jax.Array) -> jax.Array:
        u, _ = response.solve(r, {"angular_frequency": omega}, penalty=3.0)
        return response.mean_square(u) + 0.1 * jnp.sum(dyn.elasticity.loads * (u[0] - 0.5 * u[1]))

    check_gradient_fd(objective, rho, key=83, rtol=RTOL_MODULE, step=1e-5)


# --------------------------------------------------------------------------- #
# Fase 3 — Fluido (Brinkman) e acoplamentos (coupler.py)
# --------------------------------------------------------------------------- #
def _uniform_flow_module(nx: int, ny: int, convection: bool) -> BrinkmanFlow:
    grid = Grid((nx, ny), (0.0, 0.0), (2.0, 1.0))

    def bc(x: np.ndarray) -> np.ndarray:
        out = np.zeros(x.shape)
        out[..., 0] = 1.0
        return out

    return BrinkmanFlow(
        grid,
        viscosity=0.2,
        boundary_velocity=bc,
        convection=convection,
        brinkman=Brinkman(200.0, q=1.0),
    )


@pytest.mark.parametrize("convection", [False, True], ids=["stokes", "navier-stokes"])
def test_fluid_dissipation_and_drag_gradient(convection: bool) -> None:
    mod = _uniform_flow_module(10, 6, convection)

    def objective(rho: jax.Array) -> jax.Array:
        state, _ = mod.solve(rho)
        return mod.dissipated_power(state, rho) + 0.3 * mod.brinkman_force(state, rho)[0]

    check_gradient_fd(objective, _rho(mod.grid, 41), key=41, rtol=RTOL_MODULE)


def _thermo_mechanical(n: tuple[int, int] = (8, 4)) -> tuple[Diffusion, LinearElasticity]:
    grid = Grid(n, (0.0, 0.0), (2.0, 1.0))
    thermal = Diffusion(
        grid, dirichlet=lambda x: x[..., 0] < 1e-12, source=1.0, conductivity=SIMP(1e-2, 1.0, 3.0)
    )
    clamp = np.broadcast_to(
        np.isclose(grid.nodes_np()[..., 0], 0.0)[..., None], (*grid.node_shape, 2)
    )
    mech = LinearElasticity(
        grid,
        dirichlet=clamp,
        loads=nodal_point_load(grid, (2.0, 0.0), (0.0, -0.3)),
        youngs=SIMP(1e-2, 1.0, 3.0),
        thermal_expansion=0.05,
    )
    return thermal, mech


def test_coupled_cascade_thermal_to_mechanical_gradient() -> None:
    thermal, mech = _thermo_mechanical()
    system = MultiPhysics(
        {"thermal": thermal, "mech": mech},
        [Coupling("thermal", "mech", "temperature", lambda t, rho: t)],
    )
    assert system.mode == "cascade"

    def objective(rho: jax.Array) -> jax.Array:
        states, _ = system.solve(rho)
        temp = states["thermal"]
        return mech.compliance(
            states["mech"], rho, {"temperature": temp}
        ) + 0.1 * thermal.compliance(temp, rho)

    check_gradient_fd(objective, _rho(mech.grid, 51), key=51, rtol=RTOL_COUPLED)


def test_coupled_cascade_fluid_to_structure_gradient() -> None:
    fluid = _uniform_flow_module(8, 4, False)
    grid = fluid.grid
    clamp = np.broadcast_to(
        np.isclose(grid.nodes_np()[..., 1], 0.0)[..., None], (*grid.node_shape, 2)
    )
    mech = LinearElasticity(grid, dirichlet=clamp, youngs=SIMP(1e-2, 1.0, 3.0))
    system = MultiPhysics(
        {"fluid": fluid, "mech": mech},
        [Coupling("fluid", "mech", "body_force", lambda s, rho: fluid.body_force_on_solid(s, rho))],
    )

    def objective(rho: jax.Array) -> jax.Array:
        states, _ = system.solve(rho)
        f = fluid.body_force_on_solid(states["fluid"], rho)
        return mech.compliance(states["mech"], rho, {"body_force": f})

    check_gradient_fd(objective, _rho(grid, 53), key=53, rtol=RTOL_COUPLED)


def test_coupled_bidirectional_fixed_point_gradient() -> None:
    """Termo-mecânico bidirecional: T → dilatação térmica; energia de deformação → fonte de calor.

    γ pequeno: com γ = 0.5 a realimentação (energia → calor → dilatação → energia) deixa de ser
    contrativa e o ponto fixo diverge ("thermal runaway"); o motor sinaliza com NaN.
    """
    thermal, mech = _thermo_mechanical()
    gamma = 0.05
    system = MultiPhysics(
        {"thermal": thermal, "mech": mech},
        [
            Coupling("thermal", "mech", "temperature", lambda t, rho: t),
            Coupling(
                "mech",
                "thermal",
                "source",
                lambda d, rho: gamma * mech.strain_energy_density(d, rho),
            ),
        ],
        relaxation=0.8,
    )
    assert system.mode == "fixed_point"

    def objective(rho: jax.Array) -> jax.Array:
        states, _ = system.solve(rho)
        return jnp.sum(states["mech"] ** 2) + thermal.mean_value(states["thermal"])

    check_gradient_fd(objective, _rho(mech.grid, 57), key=57, rtol=RTOL_COUPLED)


def test_coupled_bidirectional_fluid_thermal_gradient() -> None:
    """Convecção natural: velocidade → advecção do calor; temperatura → empuxo (Boussinesq)."""
    fluid = _uniform_flow_module(8, 4, False)
    grid = fluid.grid
    thermal = Diffusion(
        grid, dirichlet=lambda x: x[..., 1] < 1e-12, source=1.0, conductivity=SIMP(1e-1, 1.0, 1.0)
    )
    beta = 0.5

    def buoyancy(t: jax.Array, rho: jax.Array) -> jax.Array:
        tc = fem.cell_average(t, 2)
        return jnp.stack([jnp.zeros_like(tc), beta * tc], axis=-1)

    system = MultiPhysics(
        {"fluid": fluid, "thermal": thermal},
        [
            Coupling(
                "fluid", "thermal", "advection_velocity", lambda s, rho: fluid.cell_velocity(s)
            ),
            Coupling("thermal", "fluid", "body_force", buoyancy),
        ],
    )

    def objective(rho: jax.Array) -> jax.Array:
        states, _ = system.solve(rho)
        return thermal.mean_value(states["thermal"]) + 0.1 * fluid.dissipated_power(
            states["fluid"], rho
        )

    check_gradient_fd(objective, _rho(grid, 59), key=59, rtol=RTOL_COUPLED)


def test_rtol_constants_follow_guardrail() -> None:
    assert RTOL_MODULE == 1e-4 and RTOL_COUPLED == 1e-3 and N_CELLS >= 10


# --------------------------------------------------------------------------- #
# Escoamento com forças acopladas: Lorentz (condução elétrica → fluido) e empuxo com convecção
# --------------------------------------------------------------------------- #
def _electrodes(grid: Grid, krylov: KrylovConfig | None = None) -> Diffusion:
    """Condução elétrica entre dois eletrodos: potencial 1 em x = 0 e 0 em x = L."""
    right = grid.upper[0]
    return Diffusion(
        grid,
        dirichlet=lambda x: (x[..., 0] < 1e-12) | (x[..., 0] > right - 1e-12),
        dirichlet_value=lambda x: np.where(x[..., 0] < 1e-12, 1.0, 0.0),
        source=0.0,
        conductivity=SIMP(1e-2, 1.0, 1.0),
        krylov=krylov,
    )


def test_uniform_current_drives_no_flow_in_a_closed_cavity() -> None:
    """Corrente uniforme num campo uniforme: a força de Lorentz é irrotacional e a pressão a
    equilibra. Verifica a cadeia potencial → corrente → força → escoamento num caso exato."""
    grid = Grid((10, 6), (0.0, 0.0), (2.0, 1.0))
    # caso exato, conferido a 1e-8 ou menos: mais apertado que o padrão (DR-0006)
    electric = _electrodes(grid, KrylovConfig("cg", rtol=1e-10))
    fluid = BrinkmanFlow(
        grid,
        viscosity=0.2,
        boundary_velocity=lambda x: np.zeros(x.shape),
        krylov=KrylovConfig("minres", maxiter=20000, rtol=1e-10),
    )
    system = MultiPhysics(
        {"electric": electric, "fluid": fluid},
        [
            Coupling(
                "electric",
                "fluid",
                "body_force",
                lambda t, rho: lorentz_force(electric.cell_flux(t, rho), 2.0),
            )
        ],
    )
    rho = jnp.zeros(grid.shape)
    states, _ = system.solve(rho)
    current = electric.cell_flux(states["electric"], rho)
    np.testing.assert_allclose(current[..., 0], 1e-2 * 1.0 / 2.0, rtol=1e-8)  # J = σ ΔV / L
    np.testing.assert_allclose(current[..., 1], 0.0, atol=1e-12)
    for v in states["fluid"].velocity:
        np.testing.assert_allclose(v, 0.0, atol=1e-8)
    # f = J × B = (0, −J_x B_z) ⇒ ∂p/∂y = −J_x B_z
    dpdy = jnp.diff(states["fluid"].pressure, axis=1) / grid.spacing[1]
    np.testing.assert_allclose(dpdy, -(1e-2 / 2.0) * 2.0, atol=1e-6)


@pytest.mark.parametrize("convection", [False, True], ids=["stokes", "navier-stokes"])
def test_coupled_cascade_lorentz_force_gradient(convection: bool) -> None:
    """Gradiente adjunto através de potencial elétrico → corrente → J × B → escoamento."""
    fluid = _uniform_flow_module(8, 4, convection)
    grid = fluid.grid
    electric = _electrodes(grid)
    system = MultiPhysics(
        {"electric": electric, "fluid": fluid},
        [
            Coupling(
                "electric",
                "fluid",
                "body_force",
                lambda t, rho: lorentz_force(electric.cell_flux(t, rho), 3.0),
            )
        ],
    )

    def objective(rho: jax.Array) -> jax.Array:
        states, _ = system.solve(rho)
        return fluid.dissipated_power(states["fluid"], rho) + electric.energy(
            states["electric"], rho
        )

    check_gradient_fd(objective, _rho(grid, 61), key=61, rtol=RTOL_COUPLED)


def _natural_convection_navier_stokes(adjoint: KrylovConfig | None):  # type: ignore[no-untyped-def]
    fluid = _uniform_flow_module(8, 4, True)
    grid = fluid.grid
    thermal = Diffusion(
        grid, dirichlet=lambda x: x[..., 1] < 1e-12, source=1.0, conductivity=SIMP(1e-1, 1.0, 1.0)
    )
    system = MultiPhysics(
        {"fluid": fluid, "thermal": thermal},
        [
            Coupling(
                "fluid", "thermal", "advection_velocity", lambda s, rho: fluid.cell_velocity(s)
            ),
            Coupling(
                "thermal", "fluid", "body_force", lambda t, rho: buoyancy_force(t, (0.0, -1.0), 0.5)
            ),
        ],
        adjoint=adjoint,
    )

    def objective(rho: jax.Array) -> jax.Array:
        states, _ = system.solve(rho)
        return thermal.mean_value(states["thermal"]) + 0.1 * fluid.dissipated_power(
            states["fluid"], rho
        )

    return grid, system, objective


def test_coupled_natural_convection_navier_stokes_gradient() -> None:
    """Convecção natural com o termo convectivo ativo: advecção do calor e empuxo de Boussinesq.

    Não convergia enquanto o alvo do Newton era relativo ao ponto de partida (DR-0005)."""
    grid, system, objective = _natural_convection_navier_stokes(None)
    rho = _rho(grid, 63)
    _, infos = system.solve(rho)
    assert all(bool(info.converged) for info in infos.values()), "o ponto fixo direto não convergiu"
    check_gradient_fd(objective, rho, key=63, rtol=RTOL_COUPLED)
