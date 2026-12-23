# 0016: Complete vibration studies in 2D and 3D

| | |
| :--- | :--- |
| Class | M0 on top of change 0015: no formula, tolerance or existing number changes |
| Status | accepted 2026-12-23 |
| Opened | 2026-12-23 |
| Decision | [DR-0007](../../se/decisions/math/B-physics/B4-time-frequency/DR-0007-vibration.tex), conditions 4 and 8 |
| Requirements | TEC-VIB-009 (new); validation cases TEC-VAL-008 and TEC-VAL-009 (new) |

## What

Stages 6 and 7 of the validation programme set by the owner: the engine raises the natural frequency of
a structure, from the first iteration to a part, in two and in three dimensions, over three seeds.

- `examples/ex06_vibration.py`: a box clamped on one face, a fixed mass on the opposite one, limited
  material. The objective is the aggregate frequency of change 0015.
- Figures: geometry and energy of the first mode, shapes and animation of the modes, frequencies along
  the study, spectrum of the model against that of the part.
- What each run records: the modes used, the share of their energy in leftover material at every outer
  iteration, the changes in the number of modes, and how much leftover density remains.

## Why

Change 0015 analyses designs that were drawn. DR-0007 leaves open whether a study converges, how much
leftover a real one leaves, and whether the mass law E is enough. Only studies answer.

## Rules

- A study whose modal result is not valid is not accepted, whatever its frequency.
- The verdict is recorded per seed. How many seeds make a study accepted is a decision of the owner
  (block 3) and is not taken here.
