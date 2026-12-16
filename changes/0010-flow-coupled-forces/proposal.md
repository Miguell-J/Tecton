# 0010: Flow with coupled forces: transfers and verification

| | |
| :--- | :--- |
| Class | M0 (neutral): new functions and new tests; nothing that existed computes differently |
| Status | in progress |
| Opened | 2026-12-16 |
| Requested by | Project owner, 2026-12-16: make sure Navier-Stokes and its variants, with a Lorentz force or with heat, work well |
| Requirements | TEC-FLW-001 to TEC-FLW-003 (new) |

## What

- `tecton.physics.modules.transfers`: the gradient of a nodal field at cell centres, the Lorentz
  force `J x B`, and the Boussinesq buoyancy force. `Diffusion.cell_flux` gives the flux
  `-k grad T`, which is the current density when the diffusion module solves electric conduction.
- Tests that pin down the flow module where it was only covered indirectly.

## What was already verified before this change

Poiseuille and Couette flow (exact), Kovasznay flow (Navier-Stokes, second order), a 3D cavity,
the adjoint gradient of Stokes and of Navier-Stokes against finite differences, the gradient
through fluid-to-structure coupling, and natural convection with Stokes flow.

## What this change adds

| Check | What it establishes |
| :--- | :--- |
| Hartmann profile | The drag term `alpha v` against an exact solution, second order; the same with the convective term on |
| Pressure balance | A curl-free body force in a closed cavity moves no fluid: exactly when uniform, to second order when not |
| Uniform current in a closed cavity | The chain potential, current, `J x B`, flow, on a case with an exact answer |
| Lorentz force gradient | The adjoint gradient through that chain, for Stokes and for Navier-Stokes |
| Natural convection with Navier-Stokes | The adjoint gradient of the two-way thermal coupling with the convective term on |

## What it does not establish

- **Magnetohydrodynamics is covered without induction only.** The magnetic field is given, not
  solved. The braking force `sigma (v x B) x B` enters as a drag: uniform, through the drag law
  of the flow module (the Hartmann test). A drag that follows a design-dependent conductivity
  would need the flow module to accept a second drag field.
- **Navier-Stokes on fine grids stays experimental** (README, risk R-08). Everything here runs on
  small grids. The full Navier-Stokes study (validation case TEC-VAL-004) is in the owner's Colab
  queue and has never been run.
- No turbulence, no time dependence, no free surface.
