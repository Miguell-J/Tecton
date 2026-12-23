# 0014: Revision of the decisions, and a lost solve that names its origin

| | |
| :--- | :--- |
| Class | M0 (neutral): documents, messages and tests; no computed number changes |
| Status | accepted 2026-12-23 |
| Opened | 2026-12-23 |
| Requested by | Project owner, 2026-12-23: confirmation of DR-0002 to DR-0006 with conditions, approval of DR-0007 |

## What

- Section 9, dated, in DR-0002 to DR-0006. The decided text is not rewritten.
- DR-0005, section 9.1: the bound with the condition number holds for the adjoint state, not for the
  gradient. The original section 4.1 was wrong; found by the project owner.
- DR-0003, section 9: SI only, and what the "metres and millimetres" test really checks; reference
  scales for every physics, with mass, time and frequency; conventions of two dimensions.
- TEC-ADJ-004: the bounded dense matrix of the coarsest multigrid level is an exception in the text.
- TEC-ADJ-010: each lost solve is reported with its origin.
- Evaluation of an absolute tolerance: DR-0008. Decided by the owner on 2026-12-23, alternative A:
  absolute tolerances stay zero, so no code changes.
- DR-0007: the decision and its conditions.

## What was already true

The owner asked that the true residual be checked before a solve is accepted, forward and adjoint. It
already was: `_finish` in `physics/adjoint.py` recomputes `b - A x` for every Krylov method, and the
forward path recomputes the residual of the state (TEC-ADJ-006).

## Left for later changes

The warm start measured again with multigrid, the GPU timing script and the robustness of the cycle:
change 0019.
