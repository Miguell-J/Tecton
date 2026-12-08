"""Plugins físicos: cada arquivo implementa o protocolo ``tecton.physics.base.PhysicsModule``."""

from tecton.physics.modules.diffusion import Diffusion, boundary_flux_load
from tecton.physics.modules.elasticity import LinearElasticity, nodal_point_load
from tecton.physics.modules.fluid_brinkman import BrinkmanFlow, FlowState

__all__ = [
    "BrinkmanFlow",
    "Diffusion",
    "FlowState",
    "LinearElasticity",
    "boundary_flux_load",
    "nodal_point_load",
]
