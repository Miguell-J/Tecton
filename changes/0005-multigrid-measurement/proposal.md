# 0005: Measurement of multigrid preconditioners

| | |
| :--- | :--- |
| Class | M0 (neutral): a measurement, nothing in the engine changes |
| Status | accepted, 2026-12-08 |
| Opened | 2026-12-08 |
| Decision it prepares | [DR-0004](../../se/decisions/math/C-solvers/C2-preconditioning/DR-0004-multigrid.tex) |
| Risk addressed | R-01 |
| Requirements | none new |

## What

A prototype of two multigrid cycles (rediscretised and Galerkin coarse operators), written with
NumPy and SciPy in `tools/`, outside the engine, and a script that applies it to the designs of
the MBB study and counts conjugate gradient iterations against the diagonal preconditioner.

## Why

DR-0004 recommends not choosing between its alternatives before measuring them on real designs.
The project owner asked on 2026-12-08 to go on with block 2; this measurement is the step the
record proposes and it needs no decision of its own, being class M0.

## What does not change

No computed number of any study. The prototype is not imported by the engine. The two points
that DR-0004, section 6, leaves to the owner are not decided by this change.
