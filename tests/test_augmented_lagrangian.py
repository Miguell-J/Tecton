"""Lagrangiano Aumentado (SPEC_MATH Eq. (aug_lag)) — fórmulas, atualizações e convergência.

Guardrail §4.3: "garantir que o Lagrangiano Aumentado reduz efetivamente a violação das
restrições v_k nos testes sintéticos antes de aplicá-lo a EDPs reais".
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.optimize
import numpy as np
import pytest

from tecton.optim.augmented_lagrangian import (
    ALConfig,
    ALState,
    augmented_lagrangian,
    constraint_violation,
    init_al_state,
    update_al_state,
)
from tecton.optim.continuation import ContinuationSchedule
from tecton.optim.trainer import Evaluation, Trainer, TrainerConfig


def _state(lam: list[float], mu: list[float], tau: float, v_prev: float = np.inf) -> ALState:
    return ALState(
        jnp.asarray(lam, float), jnp.asarray(mu, float), jnp.asarray(tau), jnp.asarray(v_prev)
    )


def test_formula_matches_spec_by_hand() -> None:
    st = _state([0.5, -1.0], [2.0, 0.0], tau=3.0)
    h = jnp.array([0.1, -0.2])
    g = jnp.array([0.4, -5.0])
    expected = (
        7.0
        + (0.5 * 0.1 + 1.5 * 0.01)
        + (-1.0 * -0.2 + 1.5 * 0.04)
        + ((2.0 + 1.2) ** 2 - 4.0) / 6.0
        + (0.0 - 0.0) / 6.0
    )
    np.testing.assert_allclose(augmented_lagrangian(7.0, h, g, st), expected, rtol=1e-14)


def test_phr_branches_and_c1_derivative() -> None:
    """Contrapartes numéricas de phr_of_nonneg/nonpos e hasDerivAt_phr (Lean)."""
    mu, tau = 1.5, 4.0
    st = _state([], [mu], tau)

    def term(g: jax.Array) -> jax.Array:
        return augmented_lagrangian(0.0, jnp.zeros(0), jnp.atleast_1d(g), st)

    for g in (0.3, -0.1, 2.0):  # μ + τg ≥ 0
        np.testing.assert_allclose(term(g), mu * g + tau / 2 * g**2, rtol=1e-13)
    for g in (-0.5, -10.0):  # μ + τg ≤ 0 ⇒ constante −μ²/(2τ)
        np.testing.assert_allclose(term(g), -(mu**2) / (2 * tau), rtol=1e-13)
    gs = jnp.linspace(-1.0, 1.0, 41)
    dterm = jax.vmap(jax.grad(term))(gs)
    np.testing.assert_allclose(dterm, jnp.maximum(0.0, mu + tau * gs), atol=1e-13)
    kink = -mu / tau  # derivada contínua no joelho
    assert abs(float(jax.grad(term)(kink))) < 1e-12


def test_updates_and_tau_rule() -> None:
    cfg = ALConfig(tau0=2.0, gamma_tau=3.0, tau_max=10.0, eta_v=0.5)
    st = init_al_state(1, 1, cfg)
    assert float(st.v_prev) == np.inf
    # k=0: v_{-1}=∞ ⇒ τ não aumenta; λ, μ com τ antigo
    st1, v = update_al_state(st, jnp.array([0.3]), jnp.array([0.2]), cfg)
    np.testing.assert_allclose([st1.lam[0], st1.mu[0], st1.tau, v], [0.6, 0.4, 2.0, 0.3])
    # violação não caiu por fator η ⇒ τ ← min(γτ, τ_max)
    st2, _ = update_al_state(st1, jnp.array([0.29]), jnp.array([-1.0]), cfg)
    np.testing.assert_allclose([st2.tau, st2.mu[0]], [6.0, 0.0])
    st3, _ = update_al_state(st2, jnp.array([0.28]), jnp.array([-1.0]), cfg)
    assert float(st3.tau) == 10.0  # saturação em τ_max
    # violação caiu bastante ⇒ τ mantido
    st4, _ = update_al_state(st3, jnp.array([1e-3]), jnp.array([-1.0]), cfg)
    assert float(st4.tau) == 10.0


def test_violation_measure_and_shape_checks() -> None:
    assert float(constraint_violation(jnp.zeros(0), jnp.zeros(0))) == 0.0
    np.testing.assert_allclose(
        constraint_violation(jnp.array([-0.3, 0.1]), jnp.array([-2.0, 0.2])), 0.3
    )
    st = init_al_state(2, 0, ALConfig())
    with pytest.raises(ValueError, match="formas"):
        augmented_lagrangian(0.0, jnp.zeros(3), jnp.zeros(0), st)
    for bad in (dict(tau0=0.0), dict(gamma_tau=1.0), dict(eta_v=1.0), dict(tau0=10.0, tau_max=1.0)):
        with pytest.raises(ValueError):
            ALConfig(**bad)


# --------------------------------------------------------------------------- #
# Convergência com minimização interna exata (BFGS)
# --------------------------------------------------------------------------- #
PROBLEMS = {
    # nome: (J, h, g, x0, x*, λ*, μ*)
    "igualdade": (
        lambda x: x[0] ** 2 + x[1] ** 2,
        lambda x: jnp.array([x[0] + x[1] - 1.0]),
        lambda x: jnp.zeros(0),
        [0.0, 0.0],
        [0.5, 0.5],
        [-1.0],
        [],
    ),
    "desigualdade_ativa": (
        lambda x: (x[0] - 2.0) ** 2,
        lambda x: jnp.zeros(0),
        lambda x: jnp.array([x[0] - 1.0]),
        [0.0],
        [1.0],
        [],
        [2.0],
    ),
    "desigualdade_inativa": (
        lambda x: (x[0] - 0.5) ** 2,
        lambda x: jnp.zeros(0),
        lambda x: jnp.array([x[0] - 1.0]),
        [3.0],
        [0.5],
        [],
        [0.0],
    ),
    "mista": (
        lambda x: (x[0] - 2.0) ** 2 + (x[1] - 1.0) ** 2,
        lambda x: jnp.array([x[0] - x[1]]),
        lambda x: jnp.array([x[0] + x[1] - 2.0]),
        [0.0, 0.0],
        [1.0, 1.0],
        [1.0],
        [1.0],
    ),
}


@pytest.mark.parametrize("name", list(PROBLEMS))
def test_outer_loop_converges_to_kkt_point(name: str) -> None:
    j_fn, h_fn, g_fn, x0, x_star, lam_star, mu_star = PROBLEMS[name]
    cfg = ALConfig(tau0=1.0, gamma_tau=5.0, eta_v=0.25)
    x = jnp.asarray(x0, float)
    st = init_al_state(len(lam_star), len(mu_star), cfg)
    violations = []
    for _ in range(25):

        def la(z: jax.Array, st: ALState = st) -> jax.Array:
            return augmented_lagrangian(j_fn(z), h_fn(z), g_fn(z), st)

        x = jax.scipy.optimize.minimize(la, x, method="BFGS", options={"gtol": 1e-12}).x
        st, v = update_al_state(st, h_fn(x), g_fn(x), cfg)
        violations.append(float(v))
    np.testing.assert_allclose(x, x_star, atol=1e-6)
    np.testing.assert_allclose(st.lam, lam_star, atol=1e-5)
    np.testing.assert_allclose(st.mu, mu_star, atol=1e-5)
    # guardrail §4.3: a violação é efetivamente reduzida
    assert violations[-1] < 1e-7
    if violations[0] > 0:
        assert violations[-1] < 1e-3 * violations[0]


class _Point(eqx.Module):
    x: jax.Array


def test_trainer_integration_on_synthetic_problem() -> None:
    """O laço completo (Adam + AL + continuação) satisfaz as restrições do problema misto."""
    j_fn, h_fn, g_fn, _, x_star, lam_star, mu_star = PROBLEMS["mista"]

    def problem(model: _Point, cont, key) -> Evaluation:  # type: ignore[no-untyped-def]
        x = model.x
        return Evaluation(j_fn(x), h_fn(x), g_fn(x), {"x0": x[0], "x1": x[1], "eps": cont.eps})

    cfg = TrainerConfig(
        outer_iterations=30,
        inner_steps=150,
        learning_rate=0.05,
        al=ALConfig(tau0=1.0, gamma_tau=3.0),
        verbose=False,
        continuation=ContinuationSchedule(0.5, 0.1, 0.5, 1.0, 3.0, 1.0),
    )
    res = Trainer(problem, _Point(jnp.zeros(2)), cfg).run()
    np.testing.assert_allclose(res.model.x, x_star, atol=2e-3)
    np.testing.assert_allclose(res.al_state.lam, lam_star, atol=2e-2)
    np.testing.assert_allclose(res.al_state.mu, mu_star, atol=2e-2)
    v = res.history["violation"]
    assert v[-1] < 1e-3 and v[-1] < v[0]
    assert res.history["eps"][-1] == pytest.approx(0.1) and res.history["penalty"][-1] == 3.0
