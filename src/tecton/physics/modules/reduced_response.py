"""Resposta harmônica aproximada em muitas frequências: projeção nos modos e no estado estático.

Ref: se/decisions/math/B-physics/B4-time-frequency/DR-0007-vibration.tex (§4.5, alternativa L).

Procura-se :math:`\\mathbf u\\approx V\\mathbf a` com :math:`V` formada pelos modos conhecidos e pela parte
do estado estático :math:`K^{-1}\\mathbf f` que eles não representam, e exige-se que o resíduo seja
ortogonal a :math:`V` (Galerkin). Com :math:`V^TKV=I` e :math:`V^TMV` diagonalizada uma vez, cada
frequência custa um punhado de operações.

**O que se sabe do erro.** Com modos exatos, o erro só tem componentes nos modos deixados de fora, e

.. math::

   \\|\\mathbf r\\|_{K^{-1}} \\;\\le\\; \\|\\mathbf u-V\\mathbf a\\|_K \\;\\le\\;
   \\frac{\\|\\mathbf r\\|_{K^{-1}}}{1-\\omega^2\\mu_{n+1}},
   \\qquad \\|\\mathbf r\\|_{K^{-1}} = \\omega^2\\,|a_s|\\,\\beta ,

em que :math:`a_s` é o coeficiente do estado estático e :math:`\\beta` um número calculado uma vez, com
um segundo solve estático. O limite só existe para :math:`\\omega` abaixo do primeiro modo deixado de
fora; acima dele a aproximação não é confiável e ``trusted`` é falso.

**Com amortecimento** proporcional (DR-0009, §4.5) os modos são os mesmos e os coeficientes, complexos:
no lugar de :math:`1-\\omega^2\\mu` está :math:`\\lambda(\\mu) = 1-\\omega^2\\mu + i\\omega(\\beta+\\alpha\\mu)`, e
o limite do erro divide pelo menor :math:`|\\lambda|` entre os modos deixados de fora. Uma ressonância
conhecida deixa de tornar o resultado não confiável; ``damping_dependence`` diz quanto ele depende
do amortecimento informado.

**Só para curvas.** O gradiente exige a resposta completa (alternativa J): derivar através deste
módulo levanta um erro.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from tecton.physics.base import Coupled
from tecton.physics.modules.damped_response import DampedResponse, ProportionalDamping
from tecton.physics.modules.harmonic_response import HarmonicResponse
from tecton.physics.modules.structural_dynamics import ModalResult


@jax.custom_vjp
def _curves_only(x: jax.Array) -> jax.Array:
    return x


def _curves_only_fwd(x: jax.Array) -> tuple[jax.Array, None]:
    return x, None


def _curves_only_bwd(_: None, cotangent: jax.Array) -> tuple[jax.Array]:
    raise TypeError(
        "a resposta reduzida não tem gradiente (DR-0007, alternativa L): "
        "use o solve completo de HarmonicResponse ou DampedResponse para derivar"
    )


_curves_only.defvjp(_curves_only_fwd, _curves_only_bwd)


class Sweep(NamedTuple):
    """Uma linha por frequência."""

    values: Any  # o funcional pedido, da resposta aproximada
    residual: jax.Array  # ‖(K − ω²M)Va − f‖ / ‖f‖, com os operadores completos
    error_bound: jax.Array  # limite do erro relativo na norma da energia; infinito sem limite
    margin: jax.Array  # min |1 − ω²/ω_i²| entre os modos conhecidos
    covered: jax.Array  # ω abaixo do primeiro modo deixado de fora
    trusted: jax.Array  # ``safe`` na regra da resposta e com error_bound até a tolerância
    damping_dependence: Any = None  # d ln(values) / d ln ζ; None sem amortecimento


class ReducedResponse(eqx.Module):
    """Modelo reduzido de um projeto e de uma força; construído por :func:`reduce_response`."""

    response: HarmonicResponse | DampedResponse
    damping: ProportionalDamping | None
    rho: jax.Array
    penalty: jax.Array | None
    force: jax.Array
    modal: ModalResult
    basis: jax.Array  # (m, *nós, d): V Q, com V^T K V = I e Q os vetores próprios de V^T M V
    ritz: jax.Array  # (m,) valores próprios de V^T M V
    projected_force: jax.Array  # (m,) V^T f na mesma base
    static_row: jax.Array  # (m,) peso de cada coeficiente em a_s
    beta: jax.Array  # γ na DR-0009
    static_share: jax.Array  # fração do trabalho estático que os modos não representam

    def eigenvalue(self, angular_frequency: jax.Array, mu: jax.Array) -> jax.Array:
        """Valor próprio do operador num modo com :math:`1/\\omega_i^2` = ``mu``; complexo com
        amortecimento."""
        real = 1.0 - angular_frequency**2 * mu
        if self.damping is None:
            return real
        lost = angular_frequency * (self.damping.stiffness + self.damping.mass * mu)
        return jax.lax.complex(real, lost)

    def coefficients(self, angular_frequency: jax.Array) -> jax.Array:
        return self.projected_force / self.eigenvalue(angular_frequency, self.ritz)

    def field(self, coefficients: jax.Array) -> jax.Array:
        """O campo nodal, na forma do estado da resposta completa."""
        if self.damping is None:
            return jnp.tensordot(coefficients, self.basis, axes=1)
        parts = jnp.stack((coefficients.real, coefficients.imag))
        return jnp.tensordot(parts, self.basis, axes=1)

    def state(self, angular_frequency: jax.Array | float) -> jax.Array:
        """A resposta aproximada, na forma do estado da resposta completa."""
        return self.field(self.coefficients(jnp.asarray(angular_frequency, self.ritz.dtype)))

    def _bound(self, omega: jax.Array, a: jax.Array, beyond: jax.Array) -> jax.Array:
        """Limite do erro relativo; ``beyond`` é o maior :math:`\\mu` deixado de fora."""
        static = jnp.abs(self.static_row @ a)
        if self.damping is None:
            left = 1.0 - omega**2 * beyond
            dual = omega**2 * static * self.beta
            bound = dual / (jnp.where(left > 0, left, 1.0) * jnp.linalg.norm(a))
            return jnp.where(left > 0, bound, jnp.inf)
        # λ percorre um segmento quando μ vai de 0 a ``beyond``: a sua menor distância à origem
        begin = self.eigenvalue(omega, jnp.zeros_like(beyond))
        along = self.eigenvalue(omega, beyond) - begin
        length = jnp.abs(along) ** 2
        at = -(jnp.conj(along) * begin).real / jnp.where(length > 0, length, 1.0)
        smallest = jnp.abs(begin + jnp.clip(at, 0.0, 1.0) * along)
        dual = omega * jnp.hypot(omega, self.damping.mass) * static * self.beta
        return dual / (smallest * jnp.linalg.norm(a))

    def sweep(
        self,
        angular_frequencies: jax.Array,
        functional: Callable[[jax.Array], Any],
        rtol: float = 1e-2,
    ) -> Sweep:
        """Avalia ``functional(u)`` em cada frequência, com o resíduo completo e o limite do erro."""
        response = self.response
        info = self.modal.info
        beyond = self.modal.inverse_squares[info.used - 1] * info.next_ratio
        size = jnp.linalg.norm(self.force)
        damping = self.damping

        def one(omega: jax.Array) -> Sweep:
            a = self.coefficients(omega)
            u = self.field(a)
            coupled = {"angular_frequency": omega, "force": self.force}
            values = functional(u)
            dependence: Any = None
            if damping is not None:
                coupled["mass_damping"] = jnp.asarray(damping.mass)
                coupled["stiffness_damping"] = jnp.asarray(damping.stiffness)
                # dλ/d ln ζ é a parte imaginária de λ
                lost = self.eigenvalue(omega, self.ritz)
                change = self.field(-1j * lost.imag / lost * a)
                slope = jax.jvp(functional, (u,), (change,))[1]
                dependence = jax.tree_util.tree_map(jnp.divide, slope, values)
            r = response.residual(u, self.rho, coupled, self.penalty)
            check = response.resonance(self.modal, omega)
            bound = self._bound(omega, a, beyond)
            return Sweep(
                values,
                jnp.linalg.norm(r) / size,
                bound,
                check.margin,
                check.covered,
                check.safe & (bound <= rtol),
                dependence,
            )

        return jax.lax.map(one, _curves_only(jnp.asarray(angular_frequencies, self.ritz.dtype)))


def reduce_response(
    response: HarmonicResponse | DampedResponse,
    rho: jax.Array,
    modal: ModalResult,
    coupled: Coupled | None = None,
    penalty: jax.Array | float | None = None,
) -> ReducedResponse:
    """Monta o modelo reduzido com os modos de ``modal``. Custa dois solves estáticos, sem
    amortecimento: parada, a estrutura não perde energia.

    ``modal`` deve ser do mesmo projeto e da mesma penalização. Não diferenciável.
    """
    dyn, elastic = response.dynamics, response.dynamics.elasticity
    coupled = response.check_coupled(coupled)
    rho_eff = _curves_only(response.effective_density(rho)).astype(modal.modes.dtype)
    pen = None if penalty is None else jnp.asarray(penalty, rho_eff.dtype)
    force = jnp.where(elastic.dirichlet_mask, 0.0, response.force(coupled)).astype(rho_eff.dtype)
    force = _curves_only(force)
    damping: ProportionalDamping | None = None
    undamped: HarmonicResponse | DampedResponse = response
    if isinstance(response, DampedResponse):
        alpha, beta_k = response.constants(coupled)
        damping = ProportionalDamping(
            _curves_only(jnp.asarray(alpha, rho_eff.dtype)),
            _curves_only(jnp.asarray(beta_k, rho_eff.dtype)),
        )
        undamped = response.undamped

    def static(load: jax.Array) -> jax.Array:
        still = {"angular_frequency": jnp.zeros((), load.dtype), "force": load}
        return undamped.solve(rho_eff, still, penalty=pen)[0]

    def dots(fields: jax.Array, one: jax.Array) -> jax.Array:
        return jnp.tensordot(fields, one, axes=one.ndim)

    modes = modal.modes
    u0 = static(force)
    outside = u0 - jnp.tensordot(dots(modes, force), modes, axes=1)
    energy = jnp.sum(outside * dyn.stiffness(outside, rho_eff, pen))
    # sem parte de fora (a força só excita os modos conhecidos) o vetor extra é nulo
    keep = energy > (1e-7**2) * jnp.sum(force * u0)
    outside = jnp.where(keep, outside / jnp.sqrt(jnp.where(keep, energy, 1.0)), 0.0)
    basis = jnp.concatenate((modes, outside[None]))

    heavy = jax.vmap(lambda v: dyn.mass(v, rho_eff))(basis)
    gram = basis.reshape(basis.shape[0], -1) @ heavy.reshape(basis.shape[0], -1).T
    ritz, q = jnp.linalg.eigh(0.5 * (gram + gram.T))
    # β² = ‖M s‖² na norma de K⁻¹, sem a parte que o espaço já representa
    along = dots(basis, heavy[-1])
    rest = static(heavy[-1]) - jnp.tensordot(along, basis, axes=1)
    beta = jnp.sqrt(jnp.maximum(jnp.sum(rest * dyn.stiffness(rest, rho_eff, pen)), 0.0))
    return ReducedResponse(
        response=response,
        damping=damping,
        rho=rho_eff,
        penalty=pen,
        force=force,
        modal=modal,
        basis=jnp.tensordot(q.T, basis, axes=1),
        ritz=ritz,
        projected_force=q.T @ dots(basis, force),
        static_row=q[-1],
        beta=beta,
        static_share=jnp.where(keep, energy, 0.0) / jnp.sum(force * u0),
    )
