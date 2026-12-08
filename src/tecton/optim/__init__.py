"""Otimizador: Lagrangiano Aumentado, continuação e laço de treinamento."""

from tecton.optim.augmented_lagrangian import (
    ALConfig,
    ALState,
    augmented_lagrangian,
    constraint_violation,
    init_al_state,
    update_al_state,
)
from tecton.optim.continuation import ContinuationParams, ContinuationSchedule
from tecton.optim.trainer import Evaluation, NonFiniteError, Trainer, TrainerConfig, TrainResult

__all__ = [
    "ALConfig",
    "ALState",
    "ContinuationParams",
    "ContinuationSchedule",
    "Evaluation",
    "NonFiniteError",
    "TrainResult",
    "Trainer",
    "TrainerConfig",
    "augmented_lagrangian",
    "constraint_violation",
    "init_al_state",
    "update_al_state",
]
