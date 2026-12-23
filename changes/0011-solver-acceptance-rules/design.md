# 0011: Design

## Where

| File | Change |
| :--- | :--- |
| `src/tecton/physics/adjoint.py` | `_implicit_bwd` accepts the adjoint by the window `newton_rtol`, relative to the right-hand side; `newton_krylov` and `implicit_solve` take a reference state `u_ref`; `_report_lost_adjoint` prints the message |
| `src/tecton/physics/base.py` | `PhysicsModule.solve` passes its initial state as `u_ref` when it is given a starting point `u0` |

The coupler is not touched: it already passes the previous sweep as `u0`.

## Choices inside the decision

- **`newton_atol` does not apply to the adjoint.** It is an absolute residual of the physical
  equation; the adjoint equation has other units. Nothing in the repository sets it.
- **Without `u0`, no reference is passed.** The arithmetic of a module solved alone is then the
  same operation for operation, not only the same in value.
- **Linear modules ignore the reference.** DR-0005, section 2.2: their rule already accepts a
  converged correction.
- **The message is a `jax.debug.print` inside a `lax.cond`.** The adjoint rule has no way to return a
  diagnostic to the caller. It prints only on failure, and not when the state itself was lost.

## Verification (DR-0005, section 8)

| Test | What it shows |
| :--- | :--- |
| `test_krylov_implicit.py::test_adjoint_within_the_window_is_accepted` | An adjoint that stalls between target and window gives the gradient of a tighter solve |
| `test_krylov_implicit.py::test_adjoint_beyond_the_window_is_lost_and_reported` | Beyond the window: NaN, and the message; no message when the state was lost |
| `test_trainer.py::test_lost_adjoint_stops_the_run_and_names_the_gradient` | The training loop stops and names the gradient |
| `test_krylov_implicit.py::test_newton_target_is_measured_against_the_reference_state` | From the solution, zero iterations; from near it, convergence; from rest, the same result as before |
| `test_krylov_implicit.py::test_newton_without_a_solution_is_reported_with_a_reference_state` | An equation without a root is still not converged |
| `test_fluid.py::test_navier_stokes_restarted_from_its_own_solution` | The failure of change 0010, on the same problem |
| `test_adjoint_gradients.py::test_coupled_natural_convection_navier_stokes_gradient` | TEC-FLW-003; no longer an expected failure |
| `test_multiphysics.py::test_divergent_coupling_is_flagged_not_masked` (unchanged) | A diverging coupling is still reported |

The workflow `Measurements`, option `natural-convection`, is run again to map all 15 settings.
