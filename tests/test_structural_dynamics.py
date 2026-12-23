"""Análise modal (DR-0007, §8): frequências conhecidas, energia por modo e modos falsos.

Referências: solução exata da barra, viga de Timoshenko, e a montagem esparsa independente de
``tools/vibration_prototype.py`` (matrizes próprias, solver direto do SciPy)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.optimize

from tecton.physics.eigen import EigenConfig
from tecton.physics.materials import SIMP, Linear
from tecton.physics.modules.elasticity import LinearElasticity
from tecton.physics.modules.structural_dynamics import StructuralDynamics, box_mass
from tecton.utils.grid import Grid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from vibration_prototype import (
    LAWS,
    Problem,
    frame_design,
    timoshenko_cantilever,
    void_fraction,
)

FOUR = EigenConfig(modes=4, max_modes=8)


def _clamped(shape: tuple[int, ...], size: tuple[float, ...], **options: Any) -> StructuralDynamics:
    """Corpo preso na face x = 0."""
    grid = Grid(shape, (0.0,) * len(shape), size)
    clamp = np.broadcast_to(
        np.isclose(grid.nodes_np()[..., 0], 0.0)[..., None], (*grid.node_shape, len(shape))
    )
    elastic = LinearElasticity(grid, dirichlet=clamp, youngs=SIMP(1e-4, 1.0, 3.0))
    return StructuralDynamics(elastic, **{"eigen": FOUR, **options})


def _bar(n: int, tip_mass: float = 0.0) -> tuple[StructuralDynamics, jax.Array]:
    """Barra de comprimento 1 que só se move no eixo, com massa na ponta em relação à própria."""
    height = 4.0 / n
    grid = Grid((n, 4), (0.0, 0.0), (1.0, height))
    fixed = np.zeros((*grid.node_shape, 2), bool)
    fixed[0], fixed[..., 1] = True, True
    elastic = LinearElasticity(grid, dirichlet=fixed, poisson=0.0)
    end = box_mass(grid, (1.0, 0.0), (1.0, height), tip_mass * height)
    cfg = EigenConfig(modes=1, max_modes=2)
    return StructuralDynamics(elastic, fixed_mass=end, eigen=cfg), jnp.ones(grid.shape)


def test_bar_frequency_and_order_of_convergence() -> None:
    """π/2 por unidade de comprimento; o erro cai quatro vezes por refinamento."""
    errors = []
    for n in (8, 16, 32):
        dyn, rho = _bar(n)
        result = dyn.solve(rho)
        assert bool(result.info.converged)
        omega, h = float(dyn.frequencies(result)[0]), 1.0 / n
        angle = 0.5 * np.pi * h  # solução exata do problema discreto com massa consistente
        discrete = np.sqrt(6.0 * (1.0 - np.cos(angle)) / (2.0 + np.cos(angle))) / h
        np.testing.assert_allclose(omega, discrete, rtol=1e-9)
        errors.append(omega / (0.5 * np.pi) - 1.0)
    ratios = np.array(errors[:-1]) / np.array(errors[1:])
    assert errors[-1] < 1.1e-4 and np.all((ratios > 3.9) & (ratios < 4.1))


def test_bar_with_a_fixed_mass_at_the_tip() -> None:
    """Massa igual à da barra: :math:`\\omega\\tan\\omega = 1`."""
    dyn, rho = _bar(32, tip_mass=1.0)
    omega = float(dyn.frequencies(dyn.solve(rho))[0])
    exact = scipy.optimize.brentq(lambda w: w * np.tan(w) - 1.0, 0.1, 1.5)
    np.testing.assert_allclose(omega, exact, rtol=2e-3)


def test_bending_frequency_against_timoshenko() -> None:
    """Comprimento de 20 alturas: aproxima-se do valor com cisalhamento e inércia de rotação."""
    reference = timoshenko_cantilever(20.0, 0.3)
    errors = []
    for n in (4, 8):
        dyn = _clamped((20 * n, n), (20.0, 1.0), eigen=EigenConfig(modes=1, max_modes=2))
        result = dyn.solve(jnp.ones(dyn.grid.shape))
        assert bool(result.info.converged)
        errors.append(float(dyn.frequencies(result)[0]) / reference - 1.0)
    assert 0.0 < errors[1] < 6e-3 and errors[0] / errors[1] > 3.0


def test_square_section_has_a_double_frequency() -> None:
    """Flexão nos dois planos: o par é resolvido, o segundo par é completado e o valor confere."""
    dyn = _clamped((12, 4, 4), (3.0, 1.0, 1.0), mass_law=Linear(0.0, 1.0))
    rho = np.full(dyn.grid.shape, 0.7)
    result = dyn.solve(jnp.asarray(rho))
    assert bool(result.info.converged) and bool(result.info.complete)
    assert int(result.info.used) == 5  # quatro pedidos; o quarto e o quinto são iguais
    reference = Problem(rho, dyn.grid.spacing, LAWS["SIMP, linear mass"]).lowest(5)[0]
    omega = np.asarray(dyn.frequencies(result))
    np.testing.assert_allclose(omega[:5], np.sqrt(reference), rtol=1e-9)
    np.testing.assert_allclose(omega[1], omega[0], rtol=1e-10)
    assert np.all(np.isinf(omega[5:]))
    aggregate = float(dyn.aggregate_frequency(result))
    assert omega[0] * 5 ** (-1 / 16) <= aggregate < omega[0]


@pytest.mark.parametrize(("shape", "size"), [((16, 8), (2.0, 1.0)), ((8, 4, 4), (2.0, 1.0, 1.0))])
def test_frequencies_of_a_random_design(shape: tuple[int, ...], size: tuple[float, ...]) -> None:
    """Densidades dos dois lados do corte da massa, contra a montagem esparsa independente."""
    dyn = _clamped(shape, size)
    rho = np.random.default_rng(3).uniform(0.02, 1.0, shape)
    result = dyn.solve(jnp.asarray(rho))
    count = int(result.info.used)
    assert bool(result.info.converged) and count >= 4
    problem = Problem(rho, dyn.grid.spacing, LAWS["SIMP, mass cut below 0.1"])
    np.testing.assert_allclose(
        dyn.frequencies(result)[:count], np.sqrt(problem.lowest(count)[0]), rtol=1e-9
    )


def test_energy_shares_add_up_and_balance() -> None:
    """Num modo natural as energias elástica e cinética são iguais; as frações somam 1."""
    dyn = _clamped((16, 8), (2.0, 1.0))
    point = box_mass(dyn.grid, (2.0, 0.5), (2.0, 0.5), 0.3)
    dyn = _clamped((16, 8), (2.0, 1.0), fixed_mass=point)
    rho = jnp.asarray(np.random.default_rng(5).uniform(0.05, 1.0, dyn.grid.shape))
    result = dyn.solve(rho)
    count = int(result.info.used)
    elastic, kinetic, fixed = dyn.energy_shares(result, rho)
    np.testing.assert_allclose(jnp.sum(elastic, axis=(1, 2))[:count], 1.0, rtol=1e-12)
    np.testing.assert_allclose((jnp.sum(kinetic, axis=(1, 2)) + fixed)[:count], 1.0, rtol=1e-12)
    assert float(fixed[0]) > 0.0 and bool(jnp.all(elastic >= 0)) and bool(jnp.all(kinetic >= 0))
    for i in range(count):
        mode = result.modes[i]
        strain = jnp.sum(mode * dyn.stiffness(mode, rho))
        motion = jnp.sum(mode * dyn.mass(mode, rho)) / result.inverse_squares[i]
        np.testing.assert_allclose(motion, strain, rtol=1e-9)


@pytest.mark.parametrize(
    ("structure", "penalty"),
    [("braced", 3.0), *(("triangle", p) for p in (1.0, 1.5, 2.0, 2.5, 3.0))],
)
def test_no_false_mode_with_a_cleared_void(structure: str, penalty: float) -> None:
    """As duas estruturas da DR-0007, §2.1, seis modos; o triângulo ao longo da continuação."""
    dyn = _clamped((32, 16), (2.0, 1.0), eigen=EigenConfig(modes=6, max_modes=12))
    rho = jnp.asarray(frame_design(16, 1.0, 0.0, stiff=structure == "triangle"))
    result = dyn.solve(rho, penalty)
    assessment = dyn.assess(result, rho, penalty)
    assert bool(result.info.converged) and bool(assessment.valid)
    assert float(jnp.max(assessment.void_share)) < 0.5 and float(assessment.false_weight) == 0.0
    assert 0.8 < float(assessment.cleared_ratio) < 1.33


def test_false_modes_are_reported_and_not_dropped() -> None:
    """Com 5 % de material no vazio o corte da massa não basta: o primeiro modo é falso."""
    dyn = _clamped((32, 16), (2.0, 1.0))
    design = frame_design(16, 1.0, 0.05, stiff=True)
    rho = jnp.asarray(design)
    result = dyn.solve(rho)
    assessment = dyn.assess(result, rho)
    problem = Problem(design, dyn.grid.spacing, LAWS["SIMP, mass cut below 0.1"])
    values, vectors = problem.lowest(4)
    np.testing.assert_allclose(dyn.frequencies(result)[:4], np.sqrt(values), rtol=1e-9)
    shares = [void_fraction(problem, vectors[:, i]) for i in range(4)]
    np.testing.assert_allclose(assessment.void_share[:4], shares, atol=1e-6)
    assert bool(result.info.converged) and bool(assessment.false_mode[0])
    assert float(assessment.false_weight) > 0.99 and not bool(assessment.valid)


@pytest.mark.parametrize(("haze", "expected"), [(0.05, 0.1976), (0.12, 0.1052), (0.3, 0.19)])
def test_leftover_above_the_mass_cut_is_also_caught(haze: float, expected: float) -> None:
    """Acima de 0,1 a fração de energia não vê o resto de material; o projeto esvaziado vê.

    A frequência é cinco a dez vezes menor do que a da peça, e o resultado não pode ser válido."""
    dyn = _clamped((32, 16), (2.0, 1.0))
    rho = jnp.asarray(frame_design(16, 1.0, haze, stiff=True))
    result = dyn.solve(rho)
    assessment = dyn.assess(result, rho)
    assert bool(result.info.converged)
    if haze > 0.1:
        assert not bool(jnp.any(assessment.false_mode))  # o que a primeira verificação perde
    np.testing.assert_allclose(assessment.cleared_ratio, expected, rtol=5e-3)
    assert not bool(assessment.valid)


def test_a_group_cut_by_the_limit_is_reported() -> None:
    dyn = _clamped((8, 4, 4), (2.0, 1.0, 1.0), eigen=EigenConfig(modes=1, max_modes=1))
    rho = jnp.full(dyn.grid.shape, 0.7)
    result = dyn.solve(rho)
    assessment = dyn.assess(result, rho)
    assert bool(result.info.converged) and not bool(result.info.complete)
    assert not bool(assessment.valid)
    np.testing.assert_allclose(assessment.truncation_weight, 1.0, rtol=1e-6)


def test_invalid_arguments_are_rejected() -> None:
    dyn = _clamped((8, 4), (2.0, 1.0))
    with pytest.raises(ValueError, match="fixed_mass"):
        StructuralDynamics(dyn.elasticity, fixed_mass=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="não negativa"):
        StructuralDynamics(dyn.elasticity, fixed_mass=-np.ones(dyn.grid.node_shape))
    with pytest.raises(ValueError, match="exponent"):
        StructuralDynamics(dyn.elasticity, exponent=0.5)
    with pytest.raises(ValueError, match="cleared_rtol"):
        StructuralDynamics(dyn.elasticity, cleared_rtol=1.0)
    with pytest.raises(ValueError, match="nenhum nó"):
        box_mass(dyn.grid, (5.0, 5.0), (6.0, 6.0), 1.0)
