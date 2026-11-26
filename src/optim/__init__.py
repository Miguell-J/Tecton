"""Otimizador: Lagrangiano Aumentado, continuação e laço de treinamento."""

from optim.augmented_lagrangian import (
    ALConfig,
    ALState,
    augmented_lagrangian,
    constraint_violation,
    init_al_state,
    update_al_state,
)
from optim.continuation import ContinuationParams, ContinuationSchedule
from optim.trainer import Evaluation, NonFiniteError, Trainer, TrainerConfig, TrainResult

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
