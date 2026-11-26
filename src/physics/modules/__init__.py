"""Plugins físicos: cada arquivo implementa o protocolo ``physics.base.PhysicsModule``."""

from physics.modules.diffusion import Diffusion, boundary_flux_load
from physics.modules.elasticity import LinearElasticity, nodal_point_load
from physics.modules.fluid_brinkman import BrinkmanFlow, FlowState

__all__ = [
    "BrinkmanFlow",
    "Diffusion",
    "FlowState",
    "LinearElasticity",
    "boundary_flux_load",
    "nodal_point_load",
]
