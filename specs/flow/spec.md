# Flow and its couplings

## Purpose

What the flow module is verified to do, alone and coupled to electric conduction and to heat.
Written with change 0010; the module itself is described by requirements TEC-PHY-007 and
TEC-PHY-008 and by `src/tecton/physics/modules/fluid_brinkman.py`.

The module solves steady incompressible flow with a drag term, on a staggered grid, with the
velocity prescribed on the whole boundary:
`(v . grad) v - nu lap v + grad p + alpha(rho) v = f`, `div v = 0`. The convective term is
optional (Stokes without it, Navier-Stokes with it).

## Requirement: drag and body forces (TEC-FLW-001)

The flow module shall reproduce the Hartmann profile of a channel with uniform drag at second
order, with and without the convective term, and shall keep a fluid at rest under a curl-free
body force in a closed cavity: exactly for a uniform force, to second order otherwise.

### Scenario: Hartmann profile
- Given a channel with no-slip walls, uniform drag `alpha` and the exact profile prescribed at inlet and outlet
- When the flow is solved on grids of 8, 16 and 32 cells across
- Then the error falls at second order and the pressure gradient is `-alpha U`

### Scenario: uniform force in a closed cavity
- Given a closed cavity and a uniform body force
- When the flow is solved
- Then the velocity is zero to solver accuracy and the pressure gradient equals the force

## Requirement: Lorentz force coupling (TEC-FLW-002)

The coupling of electric conduction to flow through the force `J x B`, with a prescribed magnetic
field, shall give no flow for a uniform current in a closed cavity, and its adjoint gradient
shall agree with finite differences to a relative 1e-3, for Stokes and for Navier-Stokes.

### Scenario: uniform current
- Given two electrodes on opposite walls of a closed cavity, uniform conductivity and a uniform field
- When the coupled problem is solved
- Then the current density is `sigma V / L`, the velocity is zero and the pressure gradient is `-J B`

### Scenario: gradient through the chain
- Given a random density, a through-flow and the Lorentz force of the conduction problem
- When the gradient of dissipated power plus electric energy is computed by the adjoint method
- Then it agrees with central finite differences on 12 cells

## Requirement: natural convection with the convective term (TEC-FLW-003)

The two-way coupling of flow and heat, advection of temperature by the velocity and Boussinesq
buoyancy on the fluid, shall have an adjoint gradient that agrees with finite differences to a
relative 1e-3 with the convective term of the momentum equation on.

### Scenario: gradient of the coupled problem
- Given a random density, Navier-Stokes flow and a heated domain
- When the gradient of mean temperature plus dissipated power is computed by the adjoint method
- Then it agrees with central finite differences on 12 cells

## Limits

Magnetohydrodynamics without induction only; the braking force enters as a uniform drag.
Navier-Stokes is verified on small grids. No turbulence and no time dependence.

**Two-way coupling with Navier-Stokes is not available.** With the convective term on, the fixed
point that couples flow and heat does not converge, for any relaxation or buoyancy tried, on a
problem that converges with Stokes flow. The cause is known: from the second sweep on, the Newton
iteration starts from a state that is almost converged, and its target, relative to the residual of
the starting point, falls below what rounding allows (change 0010). The remedy waits for decision
DR-0005. Requirement TEC-FLW-003 is recorded as not met and a test marked as an expected failure
watches it. One-way coupling into Navier-Stokes (the Lorentz force chain) works, and so does two-way
coupling with Stokes flow.
