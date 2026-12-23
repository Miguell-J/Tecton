# 0011: One acceptance rule for both solves, and a fixed reference for the Newton target

| | |
| :--- | :--- |
| Class | **M2 (formulation)**: which solves are accepted changes |
| Status | accepted 2026-12-23 |
| Opened | 2026-12-23 |
| Decision | [DR-0005](../../se/decisions/math/C-solvers/C4-tolerances/DR-0005-failure-policy.tex), alternatives B and F, approved by the project owner on 2026-12-23 |
| Risks addressed | R-02, R-08 |
| Requirements | TEC-ADJ-007 and TEC-ADJ-008 (new); TEC-FLW-003 |

## What

1. **The adjoint solve is judged by the rule of the forward solve.** It is accepted when the
   Krylov method converged, or when its true residual is within 1e-9 of its right-hand side.
   Beyond that the gradient is NaN and the study stops, as before.
2. **The Newton target is measured against the initial state of the module**, not against the
   state the iteration started from.
3. **A lost adjoint says so.** When the state is good and only the adjoint failed, a message gives
   its iterations and its relative residual.

## Why

DR-0005. The first removes an asymmetry: a design could have an accepted state and a rejected
gradient. The second removes the failure found in change 0010: flow and heat coupled both ways
did not converge with the convective term on, because a correct state was refused.

## What changes for a user

- A module solved alone gives the same numbers as before: it starts from the initial state, so its
  target is the same.
- Two-way coupling of heat with Navier-Stokes is expected to work; the test of TEC-FLW-003 decides.
- A study that would have stopped because the adjoint missed its target by less than a factor of ten
  now goes on.
