"""Leis universais de interpolação material :math:`\\mathcal M_m(\\rho)`.

Ref: SPEC_MATH §3, item 1:

* SIMP:      :math:`\\chi(\\rho) = \\chi_{\\min} + \\rho^p(\\chi_{\\max}-\\chi_{\\min})`, :math:`p\\ge 1`;
* RAMP:      :math:`\\chi(\\rho) = \\chi_{\\min} + \\frac{\\rho}{1+q(1-\\rho)}(\\chi_{\\max}-\\chi_{\\min})`,
  :math:`q\\ge0`;
* Brinkman:  ver :class:`Brinkman` e **docs/ERRATA.md (E1)**.

Guardrail §3.3: contraste finito — as leis constitutivas exigem :math:`\\chi_{\\min} > 0`
(operadores não-singulares). Leis de **fonte** (ex.: :math:`q(\\rho)`) não têm essa
restrição e usam :class:`Linear` / :class:`Constant`.

Continuação (SPEC_MATH §5): o parâmetro de penalização (``p`` no SIMP, ``q`` no RAMP e no
Brinkman) pode ser sobrescrito por chamada via ``penalty=`` com um valor rastreado (sem
recompilar). Ele é tratado como hiperparâmetro **não diferenciável** (``stop_gradient``).

A densidade é projetada em :math:`[0,1]` (``clip``) antes da interpolação: protege potências
fracionárias contra :math:`\\rho<0` vindo de entradas externas; :math:`\\rho_\\theta = H_\\varepsilon`
já pertence a :math:`(0,1)`.
"""

from __future__ import annotations

import abc
import math

import equinox as eqx
import jax
import jax.numpy as jnp


def _as_scalar(value: float, name: str) -> float:
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} deve ser finito, recebido {value!r}")
    return v


def _unit(rho: jax.Array) -> jax.Array:
    return jnp.clip(jnp.asarray(rho), 0.0, 1.0)


class MaterialLaw(eqx.Module):
    """Mapa diferenciável :math:`\\rho \\mapsto \\chi(\\rho)` (elemento a elemento)."""

    @abc.abstractmethod
    def __call__(self, rho: jax.Array, penalty: jax.Array | float | None = None) -> jax.Array:
        raise NotImplementedError

    @property
    def default_penalty(self) -> float | None:
        return None


class Constant(MaterialLaw):
    """:math:`\\chi(\\rho) = c` (independente do projeto)."""

    value: float

    def __init__(self, value: float):
        self.value = _as_scalar(value, "value")

    def __call__(self, rho: jax.Array, penalty: jax.Array | float | None = None) -> jax.Array:
        rho = jnp.asarray(rho)
        return jnp.full(rho.shape, self.value, dtype=rho.dtype)


class Linear(MaterialLaw):
    """:math:`\\chi(\\rho) = v_0 + \\rho\\,(v_1 - v_0)` — leis de fonte (sem exigência de positividade)."""

    value_void: float
    value_solid: float

    def __init__(self, value_void: float, value_solid: float):
        self.value_void = _as_scalar(value_void, "value_void")
        self.value_solid = _as_scalar(value_solid, "value_solid")

    def __call__(self, rho: jax.Array, penalty: jax.Array | float | None = None) -> jax.Array:
        return self.value_void + _unit(rho) * (self.value_solid - self.value_void)


class CutoffLinear(MaterialLaw):
    """:math:`\\chi(\\rho) = v\\rho` acima do corte e :math:`v\\rho\\,(6t^5 - 5t^6)`, com
    :math:`t = \\rho/\\rho_c`, abaixo dele.

    Massa na dinâmica (DR-0007, alternativa E): o material residual fica quase sem massa e deixa de
    vibrar mais devagar do que a peça. Valor e inclinação são contínuos no corte. Não depende da
    penalização da rigidez.
    """

    value_solid: float
    cutoff: float

    def __init__(self, value_solid: float = 1.0, cutoff: float = 0.1):
        self.value_solid = _as_scalar(value_solid, "value_solid")
        self.cutoff = _as_scalar(cutoff, "cutoff")
        if not 0.0 < self.cutoff < 1.0:
            raise ValueError(f"cutoff deve estar em (0, 1), recebido {cutoff}")

    def __call__(self, rho: jax.Array, penalty: jax.Array | float | None = None) -> jax.Array:
        r = _unit(rho)
        t = r / self.cutoff
        return self.value_solid * jnp.where(t > 1.0, r, r * t**5 * (6.0 - 5.0 * t))


def _check_contrast(chi_min: float, chi_max: float) -> None:
    if not chi_min > 0.0:
        raise ValueError(
            f"chi_min deve ser > 0 (contraste finito, guardrail §3.3); recebido {chi_min}"
        )
    if not chi_max > chi_min:
        raise ValueError(f"exige chi_max > chi_min; recebido {chi_max} <= {chi_min}")


class SIMP(MaterialLaw):
    """:math:`\\chi(\\rho) = \\chi_{\\min} + \\rho^p(\\chi_{\\max}-\\chi_{\\min})` — Ref: SPEC_MATH §3 (SIMP)."""

    chi_min: float
    chi_max: float
    p: float

    def __init__(self, chi_min: float, chi_max: float, p: float = 3.0):
        self.chi_min = _as_scalar(chi_min, "chi_min")
        self.chi_max = _as_scalar(chi_max, "chi_max")
        self.p = _as_scalar(p, "p")
        _check_contrast(self.chi_min, self.chi_max)
        if self.p < 1.0:
            raise ValueError(f"SIMP exige p >= 1, recebido {p}")

    @property
    def default_penalty(self) -> float:
        return self.p

    def __call__(self, rho: jax.Array, penalty: jax.Array | float | None = None) -> jax.Array:
        p = jax.lax.stop_gradient(jnp.asarray(self.p if penalty is None else penalty))
        return self.chi_min + _unit(rho) ** p * (self.chi_max - self.chi_min)


class RAMP(MaterialLaw):
    """:math:`\\chi(\\rho) = \\chi_{\\min} + \\frac{\\rho}{1+q(1-\\rho)}(\\chi_{\\max}-\\chi_{\\min})`.

    Ref: SPEC_MATH §3 (RAMP).
    """

    chi_min: float
    chi_max: float
    q: float

    def __init__(self, chi_min: float, chi_max: float, q: float = 8.0):
        self.chi_min = _as_scalar(chi_min, "chi_min")
        self.chi_max = _as_scalar(chi_max, "chi_max")
        self.q = _as_scalar(q, "q")
        _check_contrast(self.chi_min, self.chi_max)
        if self.q < 0.0:
            raise ValueError(f"RAMP exige q >= 0, recebido {q}")

    @property
    def default_penalty(self) -> float:
        return self.q

    def __call__(self, rho: jax.Array, penalty: jax.Array | float | None = None) -> jax.Array:
        q = jax.lax.stop_gradient(jnp.asarray(self.q if penalty is None else penalty))
        r = _unit(rho)
        return self.chi_min + r / (1.0 + q * (1.0 - r)) * (self.chi_max - self.chi_min)


class Brinkman(MaterialLaw):
    """Penalização de Brinkman :math:`\\alpha(\\rho)` (ρ = 1 sólido bloqueia o escoamento).

    * ``normalized=True`` (padrão, **correção verificada em Lean**, docs/ERRATA.md E1):
      :math:`\\alpha(\\rho) = \\alpha_{\\max}\\,\\rho/(1+q_\\alpha(1-\\rho))`, com
      :math:`\\alpha(0)=0`, :math:`\\alpha(1)=\\alpha_{\\max}`, estritamente crescente — é a lei RAMP
      com :math:`\\chi_{\\min}=0` e igual à fórmula da especificação dividida por :math:`q_\\alpha`.
    * ``normalized=False``: fórmula **literal** da especificação,
      :math:`\\alpha(\\rho) = \\alpha_{\\max}\\,q_\\alpha\\rho/(1+q_\\alpha(1-\\rho))`, para a qual
      :math:`\\alpha(1) = q_\\alpha\\alpha_{\\max}` e :math:`\\alpha \\equiv 0` se :math:`q_\\alpha = 0`.

    :math:`\\alpha_{\\min} = 0` é admissível: o termo viscoso mantém o operador não-singular.
    """

    alpha_max: float
    q: float
    normalized: bool = eqx.field(static=True)

    def __init__(self, alpha_max: float, q: float = 1.0, normalized: bool = True):
        self.alpha_max = _as_scalar(alpha_max, "alpha_max")
        self.q = _as_scalar(q, "q")
        self.normalized = bool(normalized)
        if self.alpha_max < 0.0:
            raise ValueError(f"alpha_max deve ser >= 0, recebido {alpha_max}")
        if self.q < 0.0:
            raise ValueError(f"q deve ser >= 0, recebido {q}")
        if not self.normalized and self.q == 0.0:
            raise ValueError(
                "forma literal da especificação com q = 0 anula a penalização (α ≡ 0); "
                "ver docs/ERRATA.md E1"
            )

    @property
    def default_penalty(self) -> float:
        return self.q

    def __call__(self, rho: jax.Array, penalty: jax.Array | float | None = None) -> jax.Array:
        q = jax.lax.stop_gradient(jnp.asarray(self.q if penalty is None else penalty))
        r = _unit(rho)
        shape = r / (1.0 + q * (1.0 - r))
        return self.alpha_max * shape if self.normalized else self.alpha_max * q * shape


def harmonic_mean(a: jax.Array, b: jax.Array) -> jax.Array:
    """Média harmônica :math:`2ab/(a+b)` (coeficientes em faces), segura para :math:`a+b=0`."""
    a, b = jnp.asarray(a), jnp.asarray(b)
    s = a + b
    safe = jnp.where(s != 0, s, 1.0)
    return jnp.where(s != 0, 2.0 * a * b / safe, 0.0)
