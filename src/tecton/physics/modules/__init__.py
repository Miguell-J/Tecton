"""Plugins físicos. Um problema estacionário implementa ``tecton.physics.base.PhysicsModule``; a análise
modal é um problema de autovalores e compõe um módulo de elasticidade."""

from tecton.physics.modules.diffusion import Diffusion, boundary_flux_load
from tecton.physics.modules.elasticity import LinearElasticity, nodal_point_load
from tecton.physics.modules.fluid_brinkman import BrinkmanFlow, FlowState
from tecton.physics.modules.harmonic_response import HarmonicResponse, Resonance
from tecton.physics.modules.structural_dynamics import (
    ModalAssessment,
    ModalResult,
    StructuralDynamics,
    box_mass,
)

__all__ = [
    "BrinkmanFlow",
    "Diffusion",
    "FlowState",
    "HarmonicResponse",
    "LinearElasticity",
    "ModalAssessment",
    "ModalResult",
    "Resonance",
    "StructuralDynamics",
    "boundary_flux_load",
    "box_mass",
    "nodal_point_load",
]
