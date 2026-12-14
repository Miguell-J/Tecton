"""Estimativa de memória de um estudo antes de ele começar (TEC-OPS-001).

A estimativa é a do compilador XLA (``memory_analysis``) para uma avaliação da física com o seu
gradiente adjunto: temporários, argumentos e saídas. É a mesma medida usada no teste de
escalamento 3D (TEC-NUM-003). Não inclui a rede neural nem o otimizador, que são pequenos diante
da física nas grades de interesse; é, portanto, um piso.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class Estimate:
    """Memória de uma avaliação da física e o limite do dispositivo, quando o JAX o informa."""

    unknowns: int
    evaluation_bytes: int | None
    device: str
    device_limit_bytes: int | None

    @property
    def exceeds(self) -> bool:
        """A avaliação não cabe no dispositivo. ``False`` quando algum dos dois é desconhecido."""
        if self.evaluation_bytes is None or self.device_limit_bytes is None:
            return False
        return self.evaluation_bytes > self.device_limit_bytes

    def describe(self) -> str:
        need = "unknown (this backend gives no memory analysis)"
        if self.evaluation_bytes is not None:
            need = format_bytes(self.evaluation_bytes)
        limit = "not reported by this device"
        if self.device_limit_bytes is not None:
            limit = format_bytes(self.device_limit_bytes)
        return (
            f"memory estimate  one physics evaluation with its gradient needs {need} "
            f"({self.unknowns} unknowns); device {self.device}, limit {limit}"
        )


def format_bytes(count: int) -> str:
    value = float(count)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024.0 or unit == "GiB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} GiB"


def device_limit() -> int | None:
    """Memória do dispositivo padrão do JAX, em bytes; ``None`` se ele não a informa (CPU)."""
    try:
        stats = jax.devices()[0].memory_stats()
    except Exception:  # dispositivos sem estatísticas levantam erros de tipos variados
        return None
    if not stats or "bytes_limit" not in stats:
        return None
    return int(stats["bytes_limit"])


def evaluation_memory(fn: Callable[..., Any], *args: Any) -> int | None:
    """Bytes que o XLA reserva para ``fn(*args)``: temporários, argumentos e saídas."""
    analysis = jax.jit(fn).lower(*args).compile().memory_analysis()
    if analysis is None:
        return None
    return int(
        analysis.temp_size_in_bytes
        + analysis.argument_size_in_bytes
        + analysis.output_size_in_bytes
    )


def estimate_physics(module: Any, objective: Callable[[jax.Array], jax.Array], fill: float) -> Estimate:
    """Estimativa para ``objective(rho)`` e seu gradiente, com ``rho`` constante de valor ``fill``."""
    rho = jnp.full(module.grid.shape, fill)
    state = module.initial_state()
    free = int(jnp.sum(~module.dirichlet_mask)) if hasattr(module, "dirichlet_mask") else int(state.size)
    return Estimate(
        unknowns=free,
        evaluation_bytes=evaluation_memory(jax.value_and_grad(objective), rho),
        device=str(jax.devices()[0]),
        device_limit_bytes=device_limit(),
    )
