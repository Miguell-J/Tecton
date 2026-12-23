"""Resposta harmônica com amortecimento: a amplitude e o atraso sob uma força que oscila.

Ref: se/decisions/math/B-physics/B4-time-frequency/DR-0009-damping.tex (alternativas A, H e J).

Sob :math:`\\mathbf f\\cos\\omega t` o movimento é
:math:`\\mathbf u(t) = \\mathbf u_r\\cos\\omega t - \\mathbf u_i\\sin\\omega t`, com

.. math:: \\big(K - \\omega^2 M + i\\omega C\\big)(\\mathbf u_r + i\\,\\mathbf u_i) = \\mathbf f,
          \\qquad C = \\alpha M + \\beta K .

* O estado é real, de forma ``(2, *nós, d)``: a parte em fase com a força e a parte a um quarto de
  ciclo dela. O contrato e a regra adjunta são os de qualquer módulo linear;
* a matriz é complexa simétrica: COCR, com o ciclo da rigidez em cada parte;
* a frequência, a força e as duas constantes do amortecimento são entradas acopladas;
* numa ressonância a amplitude é finita, e tão incerta quanto o amortecimento informado. Por isso um
  resultado perto de uma é aceito, e :meth:`DampedResponse.damping_dependence` diz quanto ele
  depende desse valor.

Não há valor padrão de amortecimento. Sem um, use :class:`HarmonicResponse`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from tecton.physics.adjoint import KrylovConfig, SolverConfig
from tecton.physics.base import Coupled, PhysicsModule
from tecton.physics.modules.harmonic_response import HarmonicResponse, Resonance
from tecton.physics.modules.structural_dynamics import ModalResult, StructuralDynamics


class ProportionalDamping(NamedTuple):
    """:math:`C = \\alpha M + \\beta K`, com ``mass`` = α e ``stiffness`` = β."""

    mass: jax.Array | float
    stiffness: jax.Array | float

    @classmethod
    def from_ratio(cls, ratio: float, first: float, second: float) -> ProportionalDamping:
        """A fração do amortecimento crítico ``ratio`` nas frequências angulares ``first`` e
        ``second``. Entre as duas a fração é um pouco menor; fora delas, maior."""
        if not 0.0 < ratio < 1.0:
            raise ValueError("ratio deve estar em (0, 1)")
        if not (first > 0.0 and second > 0.0):
            raise ValueError("as duas frequências devem ser positivas")
        return cls(2.0 * ratio * first * second / (first + second), 2.0 * ratio / (first + second))

    def ratio(self, angular_frequency: jax.Array | float) -> jax.Array | float:
        """Fração do amortecimento crítico de um modo com essa frequência."""
        return self.mass / (2.0 * angular_frequency) + self.stiffness * angular_frequency / 2.0


class _OnBothParts(eqx.Module):
    """O mesmo pré-condicionador real na parte real e na imaginária."""

    inner: Any

    def __call__(self, pair: jax.Array) -> jax.Array:
        apply = self.inner if callable(self.inner) else lambda r: self.inner * r
        return jax.vmap(apply)(pair)


class DampedResponse(PhysicsModule):
    """Amplitude e atraso sob uma força harmônica, com amortecimento proporcional."""

    COUPLING_INPUTS: ClassVar[tuple[str, ...]] = (
        "angular_frequency",
        "force",
        "mass_damping",
        "stiffness_damping",
    )

    undamped: HarmonicResponse
    damping: ProportionalDamping
    krylov: KrylovConfig = eqx.field(static=True)

    def __init__(
        self,
        undamped: HarmonicResponse,
        damping: ProportionalDamping,
        *,
        krylov: KrylovConfig | None = None,
    ):
        mass, stiffness = float(damping.mass), float(damping.stiffness)
        if not (0.0 <= mass < float("inf") and 0.0 <= stiffness < float("inf")):
            raise ValueError("as constantes do amortecimento devem ser finitas e não negativas")
        self.grid = undamped.grid
        self.design_mask = undamped.design_mask
        self.undamped = undamped
        dtype = undamped.compute_dtype
        self.damping = ProportionalDamping(jnp.asarray(mass, dtype), jnp.asarray(stiffness, dtype))
        self.krylov = krylov if krylov is not None else KrylovConfig(method="cocr", maxiter=3000)

    @property
    def dynamics(self) -> StructuralDynamics:
        return self.undamped.dynamics

    # ---------------------------------------------------------------- contrato
    def initial_state(self, dtype: Any = None) -> jax.Array:
        one = self.undamped.initial_state(self.compute_dtype if dtype is None else dtype)
        return jnp.stack((one, one))

    def material(self, rho: jax.Array, penalty: jax.Array | float | None = None) -> Any:
        """Rigidez e massa específica por célula. O amortecimento não traz lei própria."""
        return self.undamped.material(rho, penalty)

    def solver_config(self, coupled: Coupled) -> SolverConfig:
        return SolverConfig(forward=self.krylov, linear=True)

    def force(self, coupled: Coupled) -> jax.Array:
        return self.undamped.force(coupled)

    def constants(self, coupled: Coupled) -> ProportionalDamping:
        """As constantes em uso: as entradas acopladas ou as do módulo."""
        return ProportionalDamping(
            coupled.get("mass_damping", self.damping.mass),
            coupled.get("stiffness_damping", self.damping.stiffness),
        )

    def residual(
        self,
        u: jax.Array,
        rho: jax.Array,
        coupled: Coupled,
        penalty: jax.Array | float | None = None,
    ) -> jax.Array:
        dyn = self.dynamics
        fixed = dyn.elasticity.dirichlet_mask
        omega = coupled.get("angular_frequency", self.undamped.angular_frequency)
        alpha, beta = self.constants(coupled)
        moving = jnp.where(fixed, 0.0, u)
        k = jax.vmap(lambda v: dyn.stiffness(v, rho, penalty))(moving)
        m = jax.vmap(lambda v: dyn.mass(v, rho))(moving)
        elastic, lost = k - omega**2 * m, omega * (alpha * m + beta * k)
        real = elastic[0] - lost[1] - self.force(coupled)
        imaginary = elastic[1] + lost[0]
        return jnp.where(fixed, u, jnp.stack((real, imaginary)))

    def preconditioner(
        self, rho: jax.Array, coupled: Coupled, penalty: jax.Array | None, state: Any
    ) -> Any:
        return _OnBothParts(self.undamped.preconditioner(rho, {}, penalty, state[0]))

    # ---------------------------------------------------------------- funcionais
    def mean_square(self, u: jax.Array, weights: jax.Array | None = None) -> jax.Array:
        """Média nos nós, com pesos, de :math:`|\\mathbf u_r|^2 + |\\mathbf u_i|^2`: o quadrado da
        amplitude."""
        mean = self.undamped.mean_square
        return mean(u[0], weights) + mean(u[1], weights)

    def damping_dependence(
        self,
        rho: jax.Array,
        functional: Callable[[jax.Array], jax.Array],
        coupled: Coupled | None = None,
        *,
        penalty: jax.Array | float | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """``(J, d ln J / d ln ζ)`` com ``J = functional(u)`` positivo, por um solve adjunto.

        Quantos por cento ``J`` muda quando o amortecimento muda um por cento. Para uma amplitude o
        número é quase 0 longe de uma ressonância e chega a −1 numa ressonância isolada.
        """
        coupled = self.check_coupled(coupled)
        alpha, beta = self.constants(coupled)

        def value(scale: jax.Array) -> jax.Array:
            scaled = {"mass_damping": scale * alpha, "stiffness_damping": scale * beta}
            return functional(self.solve(rho, {**coupled, **scaled}, penalty=penalty)[0])

        found, slope = jax.value_and_grad(value)(jnp.ones((), self.compute_dtype))
        return found, slope / found

    # --------------------------------------------------------------- ressonância
    def resonance(self, modal: ModalResult, angular_frequency: jax.Array | float) -> Resonance:
        """Como :meth:`HarmonicResponse.resonance`, mas ``safe`` não exige distância: basta que os
        modos tenham convergido e que nenhuma ressonância abaixo da frequência seja desconhecida
        (DR-0009, alternativa J). ``margin`` continua a informar a distância."""
        found = self.undamped.resonance(modal, angular_frequency)
        return found._replace(safe=modal.info.converged & found.covered)
