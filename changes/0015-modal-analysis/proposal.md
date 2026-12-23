# 0015: Modal analysis: mass, natural frequencies, their derivative, and false modes

| | |
| :--- | :--- |
| Class | **M2 (formulation)**: a new problem is solved. No existing number changes |
| Status | accepted 2026-12-23 |
| Opened | 2026-12-23 |
| Decision | [DR-0007](../../se/decisions/math/B-physics/B4-time-frequency/DR-0007-vibration.tex), alternatives C, E and H, approved by the project owner on 2026-12-23 with conditions |
| Requirements | TEC-VIB-001 to TEC-VIB-008 (new) |

## What

Stages 1 to 5 of the validation programme set by the owner:

1. The mass matrix and its interpolation law, with an optional fixed mass.
2. A solver for the lowest natural frequencies, matrix-free, preconditioned by the multigrid cycle.
3. Its comparison with known frequencies: bar, beam, symmetric mast, fixed mass at an end.
4. The derivative of the aggregate frequency, for separate and for equal frequencies.
5. The detection of modes that live in leftover material.

## Why

Vibration was outside the scope of the engine and was brought into it by the owner (ConOps, NGO-6).
Everything else of stage 7a rests on this change: complete studies (0016), harmonic response (0017),
order reduction (0018) and measurements (0019).

## What it does not do

- It does not optimise a structure. No study has been run; that is change 0016.
- It has no damping and no response to a force.
- The study file and the command line do not know it yet.
- Single precision and a GPU were not tried.
