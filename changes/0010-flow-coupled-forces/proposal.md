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

## What the first run found

The tests were written without being run. Their first execution (CI run 49856005596) failed two
of them, for different reasons.

- **Natural convection with Navier-Stokes: the adjoint gradient is not finite with the default
  settings of the coupler.** The forward solve is the same as in the Stokes case, which passes.
  The coupled adjoint system is solved by restarted GMRES with a restart of 100 and a
  preconditioner made of the modules' own blocks, with no coupling between them. The flow module
  already records that restarted GMRES stalls on Navier-Stokes unless the restart is large. The
  test now passes a restart larger than the number of unknowns of its grid, and a second test,
  marked as an expected failure, keeps the default configuration under watch. The explanation
  (stagnation of restarted GMRES) is a hypothesis until the second CI run confirms that the
  larger restart gives a finite, correct gradient. Either way the consequence stands: on a grid
  of useful size a restart as large as the problem is not affordable, so **two-way coupled
  optimisation with Navier-Stokes is not usable today**. It needs a preconditioner for the
  coupled adjoint system.
- **Hartmann profile: the test asked for more than the grids can show.** With boundary layers
  of width 1/6 the measured rates were 1.35 and 1.72 against a threshold of 1.8. The equivalent
  one-dimensional scheme gives 1.53 and 1.79 on the same grids and tends to 2: the solver was
  right and the threshold was not. The test now uses layers of width 1/3, for which the
  one-dimensional scheme gives 1.80 and 1.91, and asks for 1.4 and 1.7 plus an absolute error.

## What it does not establish

- **Magnetohydrodynamics is covered without induction only.** The magnetic field is given, not
  solved. The braking force `sigma (v x B) x B` enters as a drag: uniform, through the drag law
  of the flow module (the Hartmann test). A drag that follows a design-dependent conductivity
  would need the flow module to accept a second drag field.
- **Navier-Stokes on fine grids stays experimental** (README, risk R-08). Everything here runs on
  small grids. The full Navier-Stokes study (validation case TEC-VAL-004) is in the owner's Colab
  queue and has never been run.
- No turbulence, no time dependence, no free surface.
