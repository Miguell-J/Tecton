"""Contrato físico, leis de material, diferenciação adjunta e plugins de EDPs."""

from tecton.physics.adjoint import (
    KrylovConfig,
    KrylovInfo,
    SolveInfo,
    SolverConfig,
    implicit_solve,
    krylov_solve,
    newton_krylov,
)
from tecton.physics.base import PhysicsModule, ks_max, p_norm
from tecton.physics.materials import (
    RAMP,
    SIMP,
    Brinkman,
    Constant,
    Linear,
    MaterialLaw,
    harmonic_mean,
)

__all__ = [
    "RAMP",
    "SIMP",
    "Brinkman",
    "Constant",
    "KrylovConfig",
    "KrylovInfo",
    "Linear",
    "MaterialLaw",
    "PhysicsModule",
    "SolveInfo",
    "SolverConfig",
    "harmonic_mean",
    "implicit_solve",
    "krylov_solve",
    "ks_max",
    "newton_krylov",
    "p_norm",
]
