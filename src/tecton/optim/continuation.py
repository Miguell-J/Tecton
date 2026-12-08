"""Agendador de continuação da nitidez da interface (ε) e da penalização material (p).

Ref: SPEC_MATH §2.1 ("esquema de continuação ε₀ > ε₁ > … > ε_min ∼ h") e §5 ("continuação
suave … ε_k ↓ ε_min … p_k ↑ p_max"). O parâmetro de penalidade τ do Lagrangiano Aumentado é
atualizado pela própria regra da Eq. (aug_lag) (``tecton.optim.augmented_lagrangian``).

Os valores são entregues ao problema como **arrays** (rastreados pelo XLA), de modo que a
continuação não provoca recompilações (guardrail §3.1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp


class ContinuationParams(NamedTuple):
    eps: jax.Array  # largura da Heaviside suave
    penalty: jax.Array  # p (SIMP) / q (RAMP, Brinkman)


@dataclass(frozen=True)
class ContinuationSchedule:
    """:math:`\\varepsilon_k = \\max(\\varepsilon_{\\min}, \\varepsilon_0 r_\\varepsilon^{k'})`,
    :math:`p_k = \\min(p_{\\max}, p_0 + k'\\Delta p)` com :math:`k' = \\max(0, k - k_0)`.

    ``eps_decay = 1`` e ``p_step = 0`` desativam cada continuação.
    """

    eps0: float
    eps_min: float
    eps_decay: float = 0.8
    p0: float = 1.0
    p_max: float = 3.0
    p_step: float = 0.5
    start: int = 0

    def __post_init__(self) -> None:
        for name in ("eps0", "eps_min", "eps_decay", "p0", "p_max", "p_step"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} deve ser finito")
        if not 0 < self.eps_min <= self.eps0:
            raise ValueError("exige 0 < eps_min <= eps0")
        if not 0 < self.eps_decay <= 1:
            raise ValueError("eps_decay deve estar em (0, 1]")
        if self.p_max < self.p0 or self.p_step < 0:
            raise ValueError("exige p_max >= p0 e p_step >= 0")
        if self.start < 0:
            raise ValueError("start deve ser >= 0")

    def values(self, k: int) -> tuple[float, float]:
        kk = max(0, k - self.start)
        eps = max(self.eps_min, self.eps0 * self.eps_decay**kk)
        pen = min(self.p_max, self.p0 + kk * self.p_step)
        return eps, pen

    def __call__(self, k: int, dtype: jnp.dtype | type | None = None) -> ContinuationParams:
        eps, pen = self.values(k)
        dtype = dtype or jnp.result_type(float)
        return ContinuationParams(jnp.asarray(eps, dtype), jnp.asarray(pen, dtype))

    def is_final(self, k: int) -> bool:
        eps, pen = self.values(k)
        return eps <= self.eps_min and pen >= self.p_max

    @staticmethod
    def constant(eps: float, penalty: float) -> ContinuationSchedule:
        return ContinuationSchedule(eps, eps, 1.0, penalty, penalty, 0.0)
