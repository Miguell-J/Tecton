# 0019: Cost of the vibration analyses, robustness of the multigrid, warm start again

| | |
| :--- | :--- |
| Class | M0: only measurements. No formula, tolerance, default or existing number changes |
| Status | accepted 2026-12-23 |
| Opened | 2026-12-23 |
| Decisions | [DR-0007](../../se/decisions/math/B-physics/B4-time-frequency/DR-0007-vibration.tex), stage 10; [DR-0004](../../se/decisions/math/C-solvers/C2-preconditioning/DR-0004-multigrid.tex) and [DR-0002](../../se/decisions/math/C-solvers/C3-initial-guess/DR-0002-warm-start.tex), section 9 |
| Requirements | none new |

## What

Three measurements ordered by the owner, each a tool that runs on a processor or on a GPU:

- `tools/measure_vibration_cost.py`: compile time, run time, memory and iterations of the static, modal
  and harmonic analyses, reported apart; and from how many frequencies on the reduced model pays.
- `tools/measure_robustness.py`: iterations of the elastic solve with members one, two and four cells
  wide, contrast from 1e-2 to 1e-9, in 2D and 3D, with each preconditioner.
- `tools/measure_warm_start.py`: extended to the multigrid preconditioner and to time, since the owner's
  criterion is a gain in total time.

The workflow "Measurements" runs them on a processor. The Colab notebook has a new group, `vibracao`, with
the first two in larger sizes and a vibration study on 64 x 32 x 32 cells; the owner runs it.

## What it does not do

It changes no default. The GPU numbers do not exist until the notebook is run.
