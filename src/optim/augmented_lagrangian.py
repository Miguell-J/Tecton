"""Lagrangiano Aumentado para igualdades e desigualdades arbitrárias.

Ref: SPEC_MATH §5, Eq. (aug_lag):

.. math::
   \\mathcal L_A^{(k)} = \\mathcal J + \\sum_j\\Big(\\lambda_j h_j + \\frac{\\tau_k}{2}h_j^2\\Big)
   + \\frac{1}{2\\tau_k}\\sum_i\\Big(\\max(0,\\mu_i + \\tau_k g_i)^2 - \\mu_i^2\\Big),

e o laço externo:

.. math::
   \\lambda_j \\leftarrow \\lambda_j + \\tau_k h_j,\\quad
   \\mu_i \\leftarrow \\max(0, \\mu_i + \\tau_k g_i),\\quad
   \\tau_{k+1} = \\begin{cases}\\min(\\gamma_\\tau\\tau_k, \\tau_{\\max}) & v_k > \\eta_v v_{k-1}\\\\
   \\tau_k & \\text{caso contrário}\\end{cases}

com :math:`v_k = \\max(\\|\\mathbf h\\|_\\infty, \\|\\max(\\mathbf 0, \\mathbf g)\\|_\\infty)`.

Verificado em Lean (``lean/SpecVerification.lean``): o termo de desigualdade é :math:`C^1` e
sua derivada em :math:`g` é exatamente :math:`\\max(0, \\mu + \\tau g)` (``hasDerivAt_phr``) — a
atualização de :math:`\\mu` é o multiplicador implícito do subproblema; idem :math:`\\lambda + \\tau h`
para igualdades (``hasDerivAt_eq_term``).

Decisões documentadas: os multiplicadores são atualizados com :math:`\\tau_k` (antigo) e só
então :math:`\\tau` é atualizado; em :math:`k = 0` adota-se :math:`v_{-1} = +\\infty`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class ALConfig:
    tau0: float = 10.0
    gamma_tau: float = 2.0
    tau_max: float = 1e6
    eta_v: float = 0.5

    def __post_init__(self) -> None:
        if not (math.isfinite(self.tau0) and self.tau0 > 0):
            raise ValueError("tau0 deve ser finito e > 0")
        if not self.gamma_tau > 1.0:
            raise ValueError("gamma_tau deve ser > 1")
        if not self.tau_max >= self.tau0:
            raise ValueError("tau_max deve ser >= tau0")
        if not 0.0 < self.eta_v < 1.0:
            raise ValueError("eta_v deve estar em (0, 1)")


class ALState(eqx.Module):
    """Estado do laço externo: :math:`(\\boldsymbol\\lambda, \\boldsymbol\\mu, \\tau, v_{k-1})`."""

    lam: jax.Array  # (N_eq,)
    mu: jax.Array  # (N_ineq,)
    tau: jax.Array  # ()
    v_prev: jax.Array  # ()

    @property
    def n_eq(self) -> int:
        return int(self.lam.shape[0])

    @property
    def n_ineq(self) -> int:
        return int(self.mu.shape[0])


def init_al_state(
    n_eq: int, n_ineq: int, config: ALConfig, dtype: np.dtype | type | None = None
) -> ALState:
    if n_eq < 0 or n_ineq < 0:
        raise ValueError("número de restrições negativo")
    dtype = dtype or jnp.result_type(float)
    return ALState(
        lam=jnp.zeros((n_eq,), dtype),
        mu=jnp.zeros((n_ineq,), dtype),
        tau=jnp.asarray(config.tau0, dtype),
        v_prev=jnp.asarray(jnp.inf, dtype),  # v_{-1} = +∞
    )


def _check_shapes(h: jax.Array, g: jax.Array, state: ALState) -> tuple[jax.Array, jax.Array]:
    h = jnp.atleast_1d(jnp.asarray(h))
    g = jnp.atleast_1d(jnp.asarray(g))
    if h.shape != state.lam.shape or g.shape != state.mu.shape:
        raise ValueError(
            f"restrições com formas h{h.shape}, g{g.shape}; estado espera "
            f"λ{state.lam.shape}, μ{state.mu.shape}"
        )
    return h, g


def augmented_lagrangian(
    objective: jax.Array, h: jax.Array, g: jax.Array, state: ALState
) -> jax.Array:
    """:math:`\\mathcal L_A^{(k)}` — Ref: Eq. (aug_lag)."""
    h, g = _check_shapes(h, g, state)
    tau = state.tau
    eq_term = jnp.sum(state.lam * h + 0.5 * tau * h**2)
    ineq_term = jnp.sum(jnp.maximum(0.0, state.mu + tau * g) ** 2 - state.mu**2) / (2.0 * tau)
    return objective + eq_term + ineq_term


def constraint_violation(h: jax.Array, g: jax.Array) -> jax.Array:
    """:math:`v = \\max(\\|\\mathbf h\\|_\\infty, \\|\\max(\\mathbf 0,\\mathbf g)\\|_\\infty)` (0 sem restrições)."""
    h = jnp.atleast_1d(jnp.asarray(h))
    g = jnp.atleast_1d(jnp.asarray(g))
    vh = jnp.max(jnp.abs(h), initial=0.0)
    vg = jnp.max(jnp.maximum(g, 0.0), initial=0.0)
    return jnp.maximum(vh, vg)


def update_al_state(
    state: ALState, h: jax.Array, g: jax.Array, config: ALConfig
) -> tuple[ALState, jax.Array]:
    """Passo externo :math:`k \\to k+1` (multiplicadores com :math:`\\tau_k`, depois :math:`\\tau`)."""
    h, g = _check_shapes(h, g, state)
    tau = state.tau
    lam = state.lam + tau * h
    mu = jnp.maximum(0.0, state.mu + tau * g)
    v = constraint_violation(h, g)
    increase = v > config.eta_v * state.v_prev
    new_tau = jnp.where(increase, jnp.minimum(config.gamma_tau * tau, config.tau_max), tau)
    return ALState(lam=lam, mu=mu, tau=new_tau.astype(tau.dtype), v_prev=v.astype(tau.dtype)), v
