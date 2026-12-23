"""Autovalores generalizados *matrix-free* (``physics/eigen.py``; DR-0007, §4.1 a §4.3 e §7).

A referência é um par de matrizes densas com espectro conhecido por construção: com
:math:`K = LL^T` e :math:`M = LU\\,\\mathrm{diag}(\\mu)\\,U^TL^T`, os valores de
:math:`M\\varphi=\\mu K\\varphi` são os :math:`\\mu` escolhidos."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

from tecton.physics.eigen import EigenConfig, EigenInfo, aggregate_largest, largest_eigenpairs

N = 48
Pencil = tuple[np.ndarray, np.ndarray]


def _pencil(values: list[float], seed: int = 0) -> Pencil:
    """Matrizes (K, M) com os valores dados e, no resto, decrescentes até zeros (M singular)."""
    rng = np.random.default_rng(seed)
    tail = np.linspace(0.5 * values[-1], 0.0, N - len(values) - 8)
    mu = np.concatenate((values, tail, np.zeros(8)))
    q, _ = np.linalg.qr(rng.standard_normal((N, N)))
    u, _ = np.linalg.qr(rng.standard_normal((N, N)))
    lower = q * np.sqrt(np.linspace(1.0, 10.0, N))
    half = lower @ u
    k, m = lower @ lower.T, (half * mu) @ half.T
    return 0.5 * (k + k.T), 0.5 * (m + m.T)


def _solve(
    pencil: Pencil, cfg: EigenConfig, dk: Any = 0.0, dm: Any = 0.0
) -> tuple[jax.Array, jax.Array, EigenInfo]:
    """Resolve com perturbações diagonais ``dk`` e ``dm``, que são os parâmetros diferenciáveis."""
    k, m = (jnp.asarray(a) for a in pencil)
    params = (jnp.broadcast_to(jnp.asarray(dk, float), (N,)), jnp.broadcast_to(dm, (N,)) + 0.0)
    return largest_eigenpairs(
        lambda v, p: m @ v + p[1] * v,
        lambda v, p: k @ v + p[0] * v,
        jnp.ones(N, bool),
        params,
        cfg,
        lambda p: 1.0 / (jnp.diagonal(k) + p[0]),
    )


def test_known_spectrum_with_semidefinite_mass() -> None:
    """Valores, resíduo verdadeiro e ortogonalidade nas duas métricas, com M singular."""
    k, m = pencil = _pencil([1.0, 0.9, 0.7, 0.5, 0.3])
    mu, modes, info = _solve(pencil, EigenConfig(modes=4, max_modes=8))
    assert bool(info.converged) and bool(info.complete) and int(info.used) == 4
    np.testing.assert_allclose(mu[:4], [1.0, 0.9, 0.7, 0.5], rtol=1e-12)
    np.testing.assert_array_equal(mu[4:], 0.0)
    np.testing.assert_allclose(info.next_ratio, 0.3 / 0.5, rtol=1e-4)
    x = np.asarray(modes[:4])
    residual = x @ m - np.asarray(mu[:4])[:, None] * (x @ k)
    relative = np.linalg.norm(residual, axis=1) / np.linalg.norm(x @ m, axis=1)
    assert relative.max() <= 1e-7
    np.testing.assert_allclose(info.residuals[:4], relative, rtol=1e-3, atol=1e-12)
    np.testing.assert_allclose(x @ k @ x.T, np.eye(4), atol=1e-7)
    np.testing.assert_allclose(x @ m @ x.T, np.diag(mu[:4]), atol=1e-7)


def test_block_grows_until_the_last_group_is_complete() -> None:
    """O quarto valor tem um vizinho a 0,2 %: o quinto entra; o seguinte está longe e não entra."""
    pencil = _pencil([1.0, 0.9, 0.7, 0.5, 0.499, 0.3])
    mu, _, info = _solve(pencil, EigenConfig(modes=4, max_modes=8))
    assert bool(info.converged) and bool(info.complete) and int(info.used) == 5
    np.testing.assert_allclose(mu[:5], [1.0, 0.9, 0.7, 0.5, 0.499], rtol=1e-12)


def test_group_larger_than_the_limit_is_reported() -> None:
    pencil = _pencil([1.0] * 7 + [0.4])
    mu, _, info = _solve(pencil, EigenConfig(modes=2, max_modes=4))
    assert bool(info.converged) and not bool(info.complete) and int(info.used) == 4
    np.testing.assert_allclose(mu[:4], 1.0, rtol=1e-12)
    np.testing.assert_allclose(info.next_ratio, 1.0, rtol=1e-4)


def test_lost_modes_are_not_finite_and_reported(capsys: pytest.CaptureFixture[str]) -> None:
    pencil = _pencil([1.0, 0.9, 0.7, 0.5, 0.3])
    cfg = EigenConfig(modes=4, max_modes=8, maxiter=2)

    def objective(dk: jax.Array) -> jax.Array:
        return aggregate_largest(_solve(pencil, cfg, dk)[0], 8.0)

    value, grad = jax.value_and_grad(objective)(jnp.zeros(N))
    jax.effects_barrier()
    assert not np.isfinite(float(value)) and not np.any(np.isfinite(np.asarray(grad)))
    assert capsys.readouterr().out.count("[autovalores]") == 1


@pytest.mark.parametrize(
    "values", [[1.0, 0.9, 0.7, 0.5, 0.3], [1.0, 1.0, 0.7, 0.5, 0.3], [1.0, 0.9, 0.7, 0.7, 0.7, 0.3]]
)
def test_aggregate_gradient_with_simple_and_equal_values(values: list[float]) -> None:
    """Contra diferenças finitas de um solver denso independente, e igual para outra base do grupo."""
    k, m = pencil = _pencil(values)
    count = 5 if values.count(0.7) == 3 else 4
    power, step = 8.0, 1e-5

    def gradient(seed: int) -> np.ndarray:
        cfg = EigenConfig(modes=4, max_modes=8, seed=seed)

        def objective(d: jax.Array) -> jax.Array:
            return aggregate_largest(_solve(pencil, cfg, d[0], d[1])[0], power)

        return np.asarray(jax.grad(objective)(jnp.zeros((2, N))))

    def dense(d: np.ndarray) -> float:
        w = scipy.linalg.eigh(m + np.diag(d[1]), k + np.diag(d[0]), eigvals_only=True)[::-1]
        return float(np.sum(w[:count] ** power) ** (1.0 / power))

    grad = gradient(0)
    scale = np.abs(grad).max()
    for row, col in [(r, c) for r in (0, 1) for c in (0, 7, 13, 22, 31, 40)]:
        d = np.zeros((2, N))
        d[row, col] = step
        reference = (dense(d) - dense(-d)) / (2 * step)
        assert abs(grad[row, col] - reference) < 1e-6 * scale
    np.testing.assert_allclose(gradient(1), grad, atol=1e-6 * scale)


def test_derivative_of_the_modes_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    """Um modo não tem derivada definida quando o seu valor é múltiplo: NaN com aviso, não zero."""
    pencil = _pencil([1.0, 0.9, 0.7, 0.5, 0.3])
    cfg = EigenConfig(modes=4, max_modes=4)
    grad = jax.grad(lambda d: jnp.sum(_solve(pencil, cfg, d)[1] ** 2))(jnp.zeros(N))
    jax.effects_barrier()
    assert not np.any(np.isfinite(np.asarray(grad)))
    assert "derivada dos modos" in capsys.readouterr().out


def test_memory_is_independent_of_the_iterations() -> None:
    """Nada é desenrolado: o executável do gradiente ocupa o mesmo com dez vezes mais iterações."""
    n = 4096
    diag = jnp.linspace(1.0, 50.0, n)

    def compiled(maxiter: int) -> Any:
        cfg = EigenConfig(modes=2, max_modes=2, maxiter=maxiter)

        def objective(theta: jax.Array) -> jax.Array:
            mu, _, _ = largest_eigenpairs(
                lambda v, p: v, lambda v, p: diag * p * v, jnp.ones(n, bool), theta, cfg
            )
            return aggregate_largest(mu, 8.0)

        return jax.jit(jax.grad(objective)).lower(jnp.ones(n)).compile().memory_analysis()

    small, large = compiled(50), compiled(500)
    if small is None or large is None:
        pytest.skip("memory_analysis indisponível neste backend")
    assert large.temp_size_in_bytes == small.temp_size_in_bytes
    assert large.temp_size_in_bytes < 500 * n * 8  # menos de um vetor por iteração


def test_aggregate_bounds_and_empty_positions() -> None:
    values = jnp.array([1.0, 0.99, 0.5, 0.2, 0.0, 0.0])
    top = aggregate_largest(values, 8.0)
    assert 1.0 <= float(top) <= 4 ** (1 / 8)
    np.testing.assert_allclose(top, float(jnp.sum(values**8.0)) ** (1 / 8), rtol=1e-14)
    assert bool(jnp.all(jnp.isfinite(jax.grad(lambda v: aggregate_largest(v, 8.0))(values))))


@pytest.mark.parametrize(
    "options",
    [
        {"modes": 0},
        {"guard": 0},
        {"modes": 4, "max_modes": 3},
        {"cluster_rtol": 0.0},
        {"rtol": 0.0},
        {"maxiter": 0},
        {"on_failure": "warn"},
    ],
)
def test_invalid_configuration_is_rejected(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        EigenConfig(**options)


def test_block_must_fit_in_the_problem() -> None:
    with pytest.raises(ValueError, match="não cabem"):
        largest_eigenpairs(lambda v, p: v, lambda v, p: p * v, jnp.ones(8, bool), jnp.ones(8))
