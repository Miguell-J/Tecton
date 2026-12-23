# 0012: Solver tolerance 1e-8 in double precision

| | |
| :--- | :--- |
| Class | **M2 (formulation)**, as classified in DR-0006 |
| Status | accepted 2026-12-23 |
| Opened | 2026-12-23 |
| Decision | [DR-0006](../../se/decisions/math/C-solvers/C4-tolerances/DR-0006-tolerance.tex), alternative B, approved by the project owner on 2026-12-23 |
| Requirements | TEC-ADJ-009 (new); TEC-ADJ-002 and TEC-ADJ-003 (unchanged thresholds) |

## What

In double precision, for the forward and the adjoint solve:

| Default | Before | Now |
| :--- | ---: | ---: |
| Relative tolerance of a Krylov solve | 1e-10 | 1e-8 |
| Acceptance window, also the target of the Newton iteration | 1e-9 | 1e-7 |

Single precision does not change. The flow module gains the argument `newton_rtol`; without it the
default applies.

## Why

DR-0006: the gradient keeps nine digits, and the tolerance moves away from the point where rounding
stops the solver, which rises with the size of the grid. About a sixth of the iterations is saved.

## What changes for a user

- Every solve in double precision stops earlier. A complete study follows another path, as it does
  between two processors (risk R-12).
- **Navier-Stokes states are accepted at 1e-7 of the initial residual instead of 1e-9.** The window
  and the Newton target are one number (`SolverConfig.newton_rtol`), so the decision moves both.
- To get the earlier accuracy: `krylov=KrylovConfig(..., rtol=1e-10)` on a module, and
  `newton_rtol=1e-9` on `BrinkmanFlow`.

## What does not change

The coupler stops when a sweep changes the states by less than 1e-9. DR-0006 does not mention it.
It can still get there: each sweep solves for a correction, to a tolerance relative to the
residual that is left.
