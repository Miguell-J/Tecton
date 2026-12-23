# 0012: Design

## Where

| File | Change |
| :--- | :--- |
| `src/tecton/physics/adjoint.py` | Two defaults: `KrylovConfig.tolerances` and `SolverConfig.newton_tolerances` |
| `src/tecton/physics/modules/fluid_brinkman.py` | Argument `newton_rtol`, passed to `SolverConfig` |
| `tools/measure_solver_time.py`, `tools/measure_tolerance.py` | The tolerance they report as the default |

`newton_rtol` on the flow module is the one addition the decision does not name. Without it a caller
could tighten the linear solves of Navier-Stokes but not the Newton iteration around them, and the
tests below could not keep their accuracy.

## Tests tighter than the new accuracy (DR-0006, section 8)

No threshold was changed. Each test below now asks for 1e-10 explicitly (and 1e-9 for Newton), which
is the arithmetic it ran with before.

| File | Tests | What they compare |
| :--- | :--- | :--- |
| `test_krylov_implicit.py` | dense reference, pytree state, saddle point, exact breakdown, linear and nonlinear implicit gradient, Newton iterations, Newton reference state | A dense or exact solution |
| `test_diffusion.py` | linear profile, two layers, energy balance, Neumann flux, advection reduced to diffusion | Exact solutions and balances |
| `test_elasticity.py` | uniaxial tension, free thermal expansion, force balance | Exact solutions and balances |
| `test_fluid.py` | Poiseuille, Couette, obstacle, 3D cavity, irrotational force, restart from the solution | Divergence at the level of the solver, exact solutions |
| `test_mac_multigrid.py`, `test_q1_multigrid.py` | agreement of two preconditioners | Two solves of one problem |
| `test_multiphysics.py` | cascade balance, fluid and structure balance | Balances |
| `test_transfers.py`, `test_adjoint_gradients.py` | flux of a uniform conductor, uniform current | Exact solutions |
| `test_scaling_3d.py` | sum of the reactions in 3D | A balance |

**At the default on purpose:** every test of the adjoint gradient against finite differences
(`test_adjoint_gradients.py`, TEC-ADJ-002 and TEC-ADJ-003), the second-order convergence tests, the
fixed point of heat and structure, natural convection, and the miniature studies.

## The reference of the gradient tests

The first CI run (51344686079) failed two tests of the adjoint gradient of elasticity, with relative
differences of 2.1e-4 and 8.5e-4 against a threshold of 1e-4. The comparison has two sides, and both
had moved to the new tolerance. A central difference divides the error of each solve by the step:
1e-8 over 1e-6 leaves room for an error of 1e-2, so the reference was less accurate than what it judged.

`tools/diagnose_gradient_reference.py` evaluates each side at three tolerances
(`evidence/gradient-reference.md`, run 51348474736). The gradient at the new default differs from the
gradient of tight solves by at most 2.0e-7 in all 18 tests, and by 3e-9 in the two that failed. Against
tightly solved differences the two failing cases agree to 6.7e-8 and 1.4e-7.

Therefore the gradient under test keeps the default tolerance and only the finite differences are solved
tightly (Krylov 1e-12, Newton 1e-9). Threshold, cells, step and error measure are unchanged. The
test became stricter about the reference, not looser about the gradient.
