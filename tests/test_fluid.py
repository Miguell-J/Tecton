"""Plugin de escoamento Stokes/Navier–Stokes–Brinkman (MAC): soluções exatas e invariantes."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tecton.physics.adjoint import KrylovConfig
from tecton.physics.materials import Brinkman
from tecton.physics.modules.fluid_brinkman import BrinkmanFlow, FlowState
from tecton.utils.grid import Grid

NU = 0.1


def _tight(convection: bool = False) -> dict[str, Any]:
    """Tolerâncias dos testes que medem divergência ou solução exata; o padrão é 1e-8 (DR-0006)."""
    if convection:
        krylov = KrylovConfig("gmres", maxiter=20000, restart=500, rtol=1e-10)
    else:
        krylov = KrylovConfig("minres", maxiter=20000, rtol=1e-10)
    return {"krylov": krylov, "newton_rtol": 1e-9}


def _poiseuille_bc(x: np.ndarray) -> np.ndarray:
    u = 4.0 * x[..., 1] * (1.0 - x[..., 1])
    return np.stack([u, np.zeros_like(u)], axis=-1)


def _channel(n: int, convection: bool = False, alpha_max: float = 1e3) -> BrinkmanFlow:
    grid = Grid((2 * n, n), (0.0, 0.0), (2.0, 1.0))
    return BrinkmanFlow(
        grid,
        viscosity=NU,
        boundary_velocity=_poiseuille_bc,
        convection=convection,
        brinkman=Brinkman(alpha_max, q=1.0),
        **_tight(convection),
    )


def test_poiseuille_second_order_divergence_free_and_dissipation() -> None:
    errors, diss = [], []
    for n in (8, 16, 32):
        mod = _channel(n)
        rho = jnp.zeros(mod.grid.shape)
        state, info = mod.solve(rho)
        assert bool(info.converged)
        xf = mod.grid.face_centers_np(0)
        exact = 4.0 * xf[..., 1] * (1.0 - xf[..., 1])
        # v_y ≠ 0 é erro de discretização O(h²): entrada/saída impõem a parábola EXATA, enquanto
        # o perfil discreto interior (fantasma de parede linear) difere em O(h²).
        errors.append(
            max(
                float(jnp.max(jnp.abs(state.velocity[0] - exact))),
                float(jnp.max(jnp.abs(state.velocity[1]))),
            )
        )
        # a célula de pressão fixada acumula os resíduos de continuidade das demais; o critério do
        # GMRES é relativo à norma total do resíduo (dominada pelas linhas de momento ~ν/h²)
        assert float(jnp.max(jnp.abs(mod.divergence(state)))) < 1e-6
        dpdx = jnp.diff(state.pressure, axis=0) / mod.grid.spacing[0]
        diss.append(float(mod.dissipated_power(state, rho)))
    # gradiente de pressão na malha mais fina: dp/dx = ν u'' = −8ν U/H² (erro O(h²))
    np.testing.assert_allclose(jnp.mean(dpdx[2:-2]), -8.0 * NU, rtol=5e-3)
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    # v_y (gerado na entrada/saída) ainda é pré-assintótico na malha mais grossa
    assert rates[-1] > 1.8 and np.all(rates > 1.5), f"taxas {rates}"
    exact_diss = 16.0 * NU * 2.0 / 3.0  # Φ = 16νLU²/(3H)
    assert abs(diss[-1] - exact_diss) / exact_diss < 1e-2


def test_couette_exact_and_navier_stokes_equals_stokes() -> None:
    """Couette u = y (parede superior móvel): o MAC reproduz perfis lineares exatamente
    (o fantasma de parede é exato) e o termo convectivo é identicamente nulo ⇒ NS = Stokes."""

    def couette(x: np.ndarray) -> np.ndarray:
        return np.stack([x[..., 1], np.zeros(x.shape[:-1])], axis=-1)

    grid = Grid((12, 6), (0.0, 0.0), (2.0, 1.0))
    rho = jnp.zeros(grid.shape)
    sols = []
    for convection in (False, True):
        mod = BrinkmanFlow(
            grid,
            viscosity=NU,
            boundary_velocity=couette,
            convection=convection,
            **_tight(convection),
        )
        state, info = mod.solve(rho)
        assert bool(info.converged)
        np.testing.assert_allclose(state.velocity[0], grid.face_centers_np(0)[..., 1], atol=1e-9)
        np.testing.assert_allclose(state.velocity[1], 0.0, atol=1e-9)
        np.testing.assert_allclose(state.pressure, 0.0, atol=1e-8)
        sols.append(state)
    np.testing.assert_allclose(sols[1].velocity[0], sols[0].velocity[0], atol=1e-9)


def _kovasznay(re: float):  # type: ignore[no-untyped-def]
    lam = re / 2.0 - math.sqrt(re**2 / 4.0 + 4.0 * math.pi**2)

    def vel(x: np.ndarray) -> np.ndarray:
        u = 1.0 - np.exp(lam * x[..., 0]) * np.cos(2 * np.pi * x[..., 1])
        v = lam / (2 * np.pi) * np.exp(lam * x[..., 0]) * np.sin(2 * np.pi * x[..., 1])
        return np.stack([u, v], axis=-1)

    return vel


def test_kovasznay_navier_stokes_second_order() -> None:
    """Solução exata de Navier–Stokes (Kovasznay, Re = 20): valida o termo convectivo."""
    re = 20.0
    vel = _kovasznay(re)
    errors = []
    # malhas pequenas: o pré-condicionador de blocos diagonais exige reinício ~ nº de incógnitas
    # com convecção (limitação documentada); as taxas usam 3 níveis até 2360 incógnitas
    for n in (8, 12, 16):
        grid = Grid((3 * n // 2, 2 * n), (-0.5, -0.5), (1.0, 1.5))
        mod = BrinkmanFlow(
            grid,
            viscosity=1.0 / re,
            boundary_velocity=vel,
            convection=True,
            balance_flux=True,
            krylov=KrylovConfig("gmres", maxiter=20000, restart=1000),
        )
        state, info = mod.solve(jnp.zeros(grid.shape))
        assert bool(info.converged)
        err = 0.0
        for a in range(2):
            exact = vel(grid.face_centers_np(a))[..., a]
            err = max(err, float(jnp.max(jnp.abs(state.velocity[a] - exact))))
        errors.append(err)
    hs = np.array([1.0 / 8, 1.0 / 12, 1.0 / 16])
    rates = np.log(np.array(errors[:-1]) / np.array(errors[1:])) / np.log(hs[:-1] / hs[1:])
    assert np.all(rates > 1.6), f"taxas {rates}, erros {errors}"


def test_stokes_brinkman_operator_is_symmetric() -> None:
    mod = _channel(6)
    rho = jax.random.uniform(jax.random.PRNGKey(0), mod.grid.shape)
    u0 = mod.initial_state()

    def jvp(v: FlowState) -> FlowState:
        return jax.jvp(lambda u: mod.residual(u, rho, {}), (u0,), (v,))[1]

    def rand(key: int) -> FlowState:
        keys = jax.random.split(jax.random.PRNGKey(key), 3)
        vel = tuple(jax.random.normal(keys[a], v.shape) for a, v in enumerate(u0.velocity))
        return FlowState(vel, jax.random.normal(keys[2], u0.pressure.shape))

    def dot(a: FlowState, b: FlowState) -> jax.Array:
        return sum(
            jnp.sum(x * y)
            for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b), strict=True)
        )  # type: ignore[return-value]

    x, y = rand(1), rand(2)
    np.testing.assert_allclose(dot(x, jvp(y)), dot(y, jvp(x)), rtol=1e-10)


def test_brinkman_obstacle_blocks_flow_and_conserves_mass() -> None:
    # Darcy ν/(α L²) ≈ 6e-5 dentro do bloco (L = 0.4)
    mod = _channel(16, alpha_max=1e4)
    grid = mod.grid
    xc = grid.cell_centers_np()
    block = (np.abs(xc[..., 0] - 1.0) < 0.2) & (np.abs(xc[..., 1] - 0.5) < 0.2)
    rho = jnp.asarray(block, float)
    state, info = mod.solve(rho)
    assert bool(info.converged)
    speed = jnp.linalg.norm(mod.cell_velocity(state), axis=-1)
    assert float(jnp.max(speed[block])) < 0.05 * float(jnp.max(speed[~block]))
    # vazão em cada coluna de faces x igual à de entrada (divergência nula)
    flux = jnp.sum(state.velocity[0], axis=1) * grid.spacing[1]
    np.testing.assert_allclose(flux, flux[0], rtol=1e-7)  # precisão do solver (1e-10)
    drag = mod.brinkman_force(state, rho)
    assert float(drag[0]) > 0 and abs(float(drag[1])) < 1e-6 * float(
        drag[0]
    )  # simetria ⇒ sem sustentação


def test_invalid_inputs() -> None:
    grid = Grid((4, 4), (0.0, 0.0), (1.0, 1.0))
    with pytest.raises(ValueError, match="fluxo"):
        BrinkmanFlow(
            grid,
            viscosity=1.0,
            boundary_velocity=lambda x: (
                np.stack([np.ones(x.shape[:-1]), np.zeros(x.shape[:-1])], -1) * (x[..., :1] < 0.5)
            ),
        )
    with pytest.raises(ValueError, match="viscosity"):
        BrinkmanFlow(grid, viscosity=0.0, boundary_velocity=lambda x: np.zeros(x.shape))
    with pytest.raises(ValueError, match="forma"):
        BrinkmanFlow(grid, viscosity=1.0, boundary_velocity=lambda x: np.zeros(x.shape[:-1]))
    mod = BrinkmanFlow(grid, viscosity=1.0, boundary_velocity=lambda x: np.zeros(x.shape))
    state, info = mod.solve(jnp.zeros(grid.shape))  # fluido em repouso
    assert bool(info.converged)
    assert float(jnp.max(jnp.abs(state.velocity[0]))) == 0.0


def test_3d_lid_driven_cavity_solves_and_is_divergence_free() -> None:
    grid = Grid.uniform(3, 6, 0.0, 1.0)

    def lid(x: np.ndarray) -> np.ndarray:
        out = np.zeros(x.shape)
        out[..., 0] = np.isclose(x[..., 2], 1.0).astype(float)
        return out

    mod = BrinkmanFlow(grid, viscosity=1.0, boundary_velocity=lid, **_tight())
    state, info = mod.solve(jnp.zeros(grid.shape))
    assert bool(info.converged)
    assert float(jnp.max(jnp.abs(mod.divergence(state)))) < 1e-6
    assert float(mod.dissipated_power(state, jnp.zeros(grid.shape))) > 0


def test_navier_stokes_restarted_from_its_own_solution() -> None:
    """Resolver de novo a partir da solução, como faz cada varredura do acoplador (DR-0005).

    Com o alvo relativo ao ponto de partida, este solve chegava a um resíduo de 1,4e-13 e era
    declarado não convergido (mudança 0010)."""

    def through_flow(x: np.ndarray) -> np.ndarray:
        out = np.zeros(x.shape)
        out[..., 0] = 1.0
        return out

    grid = Grid((8, 4), (0.0, 0.0), (2.0, 1.0))
    mod = BrinkmanFlow(
        grid,
        viscosity=0.2,
        boundary_velocity=through_flow,
        convection=True,
        brinkman=Brinkman(200.0, q=1.0),
        **_tight(True),
    )
    rho = 0.15 + 0.7 * jax.random.uniform(jax.random.PRNGKey(63), grid.shape)
    first, info = mod.solve(rho)
    assert bool(info.converged)
    again, info = mod.solve(rho, u0=first)
    assert bool(info.converged) and int(info.newton_iterations) == 0
    for a, b in zip(jax.tree_util.tree_leaves(again), jax.tree_util.tree_leaves(first), strict=True):
        np.testing.assert_array_equal(a, b)

    moved = jax.tree_util.tree_map(lambda v: v * (1.0 + 1e-5), first)
    near, info = mod.solve(rho, u0=moved)
    assert bool(info.converged) and int(info.newton_iterations) >= 1
    for a, b in zip(near.velocity, first.velocity, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-7)


def test_hartmann_channel_profile_second_order() -> None:
    """Arrasto uniforme :math:`\\alpha\\mathbf v` num canal: :math:`\\nu u'' - \\alpha u = p_x` tem
    o perfil :math:`u = U\\,(1 - \\cosh(m(y - \\tfrac12))/\\cosh(m/2))`, :math:`m = \\sqrt{\\alpha/\\nu}`.

    É o perfil de Hartmann (escoamento entre placas com campo magnético transversal, em que a
    força :math:`\\sigma(\\mathbf v\\times\\mathbf B)\\times\\mathbf B = -\\sigma B^2 u` freia o fluido)
    e o de Brinkman num meio poroso. Verifica o termo de arrasto contra uma solução exata."""
    from tecton.physics.materials import Constant

    m = 3.0
    alpha = m * m * NU

    def profile(y: np.ndarray) -> np.ndarray:
        return 1.0 - np.cosh(m * (y - 0.5)) / np.cosh(m / 2.0)

    def bc(x: np.ndarray) -> np.ndarray:
        u = profile(x[..., 1])
        return np.stack([u, np.zeros_like(u)], axis=-1)

    errors = []
    for n in (8, 16, 32):
        grid = Grid((2 * n, n), (0.0, 0.0), (2.0, 1.0))
        mod = BrinkmanFlow(grid, viscosity=NU, boundary_velocity=bc, brinkman=Constant(alpha))
        state, info = mod.solve(jnp.zeros(grid.shape))
        assert bool(info.converged)
        exact = profile(grid.face_centers_np(0)[..., 1])
        errors.append(
            max(
                float(jnp.max(jnp.abs(state.velocity[0] - exact))),
                float(jnp.max(jnp.abs(state.velocity[1]))),
            )
        )
        dpdx = jnp.diff(state.pressure, axis=0) / grid.spacing[0]
    # ν u'' − α u = −α U em todo o canal: gradiente de pressão constante
    np.testing.assert_allclose(jnp.mean(dpdx[2:-2]), -alpha, rtol=2e-2)
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    # O perfil tem camadas limite de espessura 1/m junto às paredes: com 8 células a taxa ainda
    # é pré-assintótica. O esquema 1D equivalente (fantasma u_g = −u) dá taxas 1,80 e 1,91
    # nestas grades e erro 1,0e-3 na mais fina; a taxa tende a 2.
    assert rates[-1] > 1.7 and np.all(rates > 1.4), f"taxas {rates}, erros {errors}"
    assert errors[-1] < 2e-3, f"erros {errors}"

    # No contínuo o escoamento é plenamente desenvolvido e o termo convectivo é nulo. No
    # discreto, a entrada e a saída impõem o perfil exato e o interior tem o perfil discreto,
    # que difere em O(h²): há uma pequena região de desenvolvimento, e Navier–Stokes e Stokes
    # diferem nessa ordem (4,8e-4 medido nesta grade), não ao nível do solver. (No teste de
    # Couette o perfil é linear, exato no discreto, e os dois coincidem.)
    grid = Grid((16, 8), (0.0, 0.0), (2.0, 1.0))
    rho = jnp.zeros(grid.shape)
    pair = []
    for convection in (False, True):
        mod = BrinkmanFlow(
            grid, viscosity=NU, boundary_velocity=bc, brinkman=Constant(alpha), convection=convection
        )
        state, info = mod.solve(rho)
        assert bool(info.converged)
        pair.append(state)
    np.testing.assert_allclose(pair[1].velocity[0], pair[0].velocity[0], atol=3e-3)
    np.testing.assert_allclose(pair[1].velocity[1], pair[0].velocity[1], atol=3e-3)


def test_gradient_body_force_is_balanced_by_pressure() -> None:
    """Força de corpo irrotacional numa cavidade fechada não move o fluido: a pressão a equilibra.

    Uniforme: equilíbrio exato (pressão linear). Não uniforme, dada nos centros das células: o
    desequilíbrio discreto é :math:`O(h^2)`."""

    def still(x: np.ndarray) -> np.ndarray:
        return np.zeros(x.shape)

    grid = Grid((12, 8), (0.0, 0.0), (1.5, 1.0))
    mod = BrinkmanFlow(
        grid, viscosity=NU, boundary_velocity=still, body_force=(0.3, -1.0), **_tight()
    )
    state, info = mod.solve(jnp.zeros(grid.shape))
    assert bool(info.converged)
    np.testing.assert_allclose(state.velocity[0], 0.0, atol=1e-9)
    np.testing.assert_allclose(state.velocity[1], 0.0, atol=1e-9)
    np.testing.assert_allclose(jnp.diff(state.pressure, axis=0) / grid.spacing[0], 0.3, atol=1e-6)
    np.testing.assert_allclose(jnp.diff(state.pressure, axis=1) / grid.spacing[1], -1.0, atol=1e-6)

    speeds = []
    for n in (8, 16, 32):
        grid = Grid((n, n), (0.0, 0.0), (1.0, 1.0))
        mod = BrinkmanFlow(grid, viscosity=NU, boundary_velocity=still, **_tight())
        xc = np.asarray(grid.cell_centers())
        x, y = xc[..., 0], xc[..., 1]
        force = np.stack(  # ∇(sin πx · cos πy)
            [np.pi * np.cos(np.pi * x) * np.cos(np.pi * y), -np.pi * np.sin(np.pi * x) * np.sin(np.pi * y)],
            axis=-1,
        )
        state, info = mod.solve(jnp.zeros(grid.shape), {"body_force": jnp.asarray(force)})
        assert bool(info.converged)
        speeds.append(max(float(jnp.max(jnp.abs(v))) for v in state.velocity))
    rates = np.log2(np.array(speeds[:-1]) / np.maximum(np.array(speeds[1:]), 1e-300))
    assert speeds[-1] < 1e-9 or np.all(rates > 1.5), f"velocidades {speeds}, taxas {rates}"
