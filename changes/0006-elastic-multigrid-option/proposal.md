# 0006: Multigrid preconditioner for elasticity and diffusion, as an option

| | |
| :--- | :--- |
| Class | M0 as delivered: the option is off by default and no computed number changes. Switching it on in a study is M1 and is the subject of DR-0004, which is not decided. |
| Status | in progress: waiting for the CI evidence of the second part (diffusion, study-file key, level rule, timing script) |
| Opened | 2026-12-08 |
| Decision it serves | [DR-0004](../../se/decisions/math/C-solvers/C2-preconditioning/DR-0004-multigrid.tex), alternative B |
| Risk addressed | R-01 |
| Requirements | TEC-PRE-001 to TEC-PRE-004 (new) |

## What

`LinearElasticity(..., multigrid=True)` and `Diffusion(..., multigrid=True)` precondition
conjugate gradients with a geometric V-cycle (rediscretised coarse problems, alternative B of
DR-0004), matrix-free in JAX. Without the argument the modules behave exactly as before. A study
file switches it on with `physics.elasticity.solver.preconditioner: multigrid`.

## Why

The owner asked on 2026-12-08 for the code and the tools to be ready, and will run studies on a
GPU later. The measurement of DR-0004 showed 1 327 iterations falling to about 50. Delivering the
cycle as an option makes it available for timing on the target hardware without deciding
anything: the default stays the diagonal preconditioner until the owner decides DR-0004.

## What does not change

Every existing study, test and result. The three points of DR-0004, section 6, stay open; the
option exposes both answers to the first one (`coarse_solver="exact"` or `"jacobi"`).
