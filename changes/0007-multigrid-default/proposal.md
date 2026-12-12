# 0007: Multigrid as the default preconditioner

| | |
| :--- | :--- |
| Class | **M1 (numerical)**: same equations, different arithmetic; the last digits of every elasticity and diffusion result change |
| Status | accepted |
| Opened | 2026-12-09 |
| Decision | [DR-0004](../../se/decisions/math/C-solvers/C2-preconditioning/DR-0004-multigrid.tex), alternative B, approved by the project owner on 2026-12-09 |
| Risk addressed | R-01 |
| Requirements | TEC-PRE-001 reworded; TEC-ADJ-004 gains a recorded deviation |

## What

The multigrid cycle of change 0006 becomes the default preconditioner of `LinearElasticity` and
`Diffusion`: `multigrid="auto"`. The examples gain `--preconditioner {auto,diagonal}` and the
study file the value `auto`, both defaulting to it.

## Why

Measured in DR-0004: 1 327 conjugate gradient iterations per solve fall to about 50 for
elasticity and 460 to 27 for diffusion, and stay there when the grid is refined; with the
engine's code on a processor one physics evaluation is 3 to 9 times faster.

## What changes for a user

- Solver arithmetic changes and optimisation can produce different topologies. The
  [six validation studies](comparison.md) retained every acceptance criterion and verdict.
- A study on a grid that cannot be coarsened (an odd number of cells, or supports that vanish on
  the coarser grid) runs as before, with the diagonal preconditioner.
- `multigrid=False`, `--preconditioner diagonal` or `preconditioner: diagonal` give the earlier
  arithmetic.
