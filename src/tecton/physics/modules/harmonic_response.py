"""Resposta harmônica de uma estrutura elástica: a amplitude sob uma força que oscila.

Ref: se/decisions/math/B-physics/B4-time-frequency/DR-0007-vibration.tex (§4.4, alternativa J).

Sob :math:`\\mathbf f\\cos\\omega t`, sem amortecimento, :math:`\\mathbf u(t) = \\mathbf u\\cos\\omega t` com

.. math:: \\big(K(\\rho) - \\omega^2 M(\\rho)\\big)\\,\\mathbf u = \\mathbf f .

* A matriz é simétrica e, acima da primeira ressonância, indefinida: MINRES, pré-condicionado pelo
  mesmo ciclo da rigidez. O adjunto é o de qualquer módulo linear, com um solve completo;
* a frequência (``angular_frequency``) e a força nodal (``force``) são entradas acopladas: podem ser
  traçadas e diferenciadas, e mudar uma delas não recompila nada;
* numa ressonância o sistema é singular e a amplitude, sem amortecimento, não tem limite.
  :meth:`HarmonicResponse.resonance` mede a distância com as frequências naturais já calculadas. O
  solve sozinho não basta: perto da ressonância ele pode convergir para uma amplitude enorme.

Amortecimento soma :math:`i\\omega C` ao operador e torna a incógnita complexa; não está aqui.
"""

from __future__ import annotations

from typing import Any, ClassVar, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from tecton.physics.adjoint import KrylovConfig, SolverConfig
from tecton.physics.base import Coupled, PhysicsModule
from tecton.physics.modules.structural_dynamics import ModalResult, StructuralDynamics


class Resonance(NamedTuple):
    """Distância de uma frequência às ressonâncias (não diferenciável)."""

    nearest: jax.Array  # índice do modo mais próximo
    margin: jax.Array  # min |1 − ω²/ω_i²| entre os modos conhecidos
    covered: jax.Array  # nenhuma ressonância abaixo de ω ficou fora dos modos conhecidos
    safe: jax.Array  # modos convergidos, ω coberta e margem acima do mínimo


class HarmonicResponse(PhysicsModule):
    """Amplitude :math:`\\mathbf u` sob uma força harmônica, sem amortecimento."""

    COUPLING_INPUTS: ClassVar[tuple[str, ...]] = ("angular_frequency", "force")

    dynamics: StructuralDynamics
    angular_frequency: jax.Array
    krylov: KrylovConfig = eqx.field(static=True)
    min_margin: float = eqx.field(static=True)

    def __init__(
        self,
        dynamics: StructuralDynamics,
        angular_frequency: float = 0.0,
        *,
        krylov: KrylovConfig | None = None,
        min_margin: float = 0.02,
    ):
        elastic = dynamics.elasticity
        if bool(jnp.any(elastic.dirichlet_values != 0)):
            raise ValueError(
                "resposta harmônica com deslocamento prescrito não nulo não é suportada"
            )
        if not 0.0 < min_margin < 1.0:
            raise ValueError("min_margin deve estar em (0, 1)")
        self.grid = elastic.grid
        self.design_mask = elastic.design_mask
        self.dynamics = dynamics
        self.angular_frequency = jnp.asarray(angular_frequency, elastic.compute_dtype)
        self.krylov = krylov if krylov is not None else KrylovConfig(method="minres", maxiter=3000)
        self.min_margin = float(min_margin)

    # ---------------------------------------------------------------- contrato
    def initial_state(self, dtype: Any = None) -> jax.Array:
        return jnp.zeros(
            self.dynamics.elasticity.dirichlet_mask.shape,
            self.compute_dtype if dtype is None else dtype,
        )

    def material(self, rho: jax.Array, penalty: jax.Array | float | None = None) -> Any:
        """Rigidez e massa específica por célula."""
        return self.dynamics.elasticity.material(rho, penalty), self.dynamics.mass_law(rho)

    def solver_config(self, coupled: Coupled) -> SolverConfig:
        return SolverConfig(forward=self.krylov, linear=True)

    def force(self, coupled: Coupled) -> jax.Array:
        """Amplitude da força nodal: a entrada ``force`` ou as cargas do módulo de elasticidade."""
        return jnp.asarray(coupled.get("force", self.dynamics.elasticity.loads))

    def residual(
        self,
        u: jax.Array,
        rho: jax.Array,
        coupled: Coupled,
        penalty: jax.Array | float | None = None,
    ) -> jax.Array:
        fixed = self.dynamics.elasticity.dirichlet_mask
        omega = coupled.get("angular_frequency", self.angular_frequency)
        moving = jnp.where(fixed, 0.0, u)
        inner = self.dynamics.stiffness(moving, rho, penalty)
        inner = inner - omega**2 * self.dynamics.mass(moving, rho) - self.force(coupled)
        return jnp.where(fixed, u, inner)

    def preconditioner(
        self, rho: jax.Array, coupled: Coupled, penalty: jax.Array | None, state: Any
    ) -> Any:
        """O da rigidez, definido positivo como o MINRES exige; serve de um lado e do outro das
        primeiras ressonâncias."""
        return self.dynamics.elasticity.preconditioner(rho, {}, penalty, state)

    # ---------------------------------------------------------------- funcionais
    def dynamic_compliance(self, u: jax.Array, coupled: Coupled | None = None) -> jax.Array:
        """:math:`\\mathbf f^T\\mathbf u`. Troca de sinal em cada ressonância: serve abaixo da
        primeira, onde é positiva."""
        return jnp.sum(self.force(self.check_coupled(coupled)) * u)

    def mean_square(self, u: jax.Array, weights: jax.Array | None = None) -> jax.Array:
        """Média de :math:`|\\mathbf u|^2` nos nós, com pesos: não negativa em qualquer frequência."""
        size = jnp.sum(u**2, axis=-1)
        if weights is None:
            return jnp.mean(size)
        w = jnp.asarray(weights, size.dtype)
        return jnp.sum(w * size) / jnp.sum(w)

    # --------------------------------------------------------------- ressonância
    def resonance(self, modal: ModalResult, angular_frequency: jax.Array | float) -> Resonance:
        """Distância de ``angular_frequency`` às frequências naturais de ``modal``.

        :math:`1-\\omega^2\\mu_i` são os valores próprios de :math:`K^{-1}(K-\\omega^2M)`: o menor em
        módulo diz quão perto de singular está o sistema, e a amplitude cresce com o seu inverso.
        Os modos fora de ``modal`` têm :math:`\\mu` até ``info.next_ratio`` vezes o último: se
        :math:`\\omega` os alcança, pode haver ressonância desconhecida e ``covered`` é falso.
        """
        modal = jax.lax.stop_gradient(modal)
        square = jax.lax.stop_gradient(jnp.asarray(angular_frequency)) ** 2
        mu, info = modal.inverse_squares, modal.info
        gap = jnp.abs(1.0 - square * mu)
        gap = jnp.where(jnp.arange(mu.shape[0]) < info.used, gap, jnp.inf)
        beyond = mu[info.used - 1] * info.next_ratio
        margin = jnp.min(gap)
        covered = 1.0 - square * beyond >= self.min_margin
        safe = info.converged & covered & (margin >= self.min_margin)
        return Resonance(jnp.argmin(gap), margin, covered, safe)
