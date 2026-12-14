# 0008: Memory estimate before a study starts

| | |
| :--- | :--- |
| Class | M0 (neutral): nothing computed by a study changes |
| Status | accepted, 2026-12-14 |
| Opened | 2026-12-14 |
| Risk addressed | R-06 |
| Requirements | TEC-OPS-001 (new) |

## What

`tecton run` prints, before it starts, how much memory one physics evaluation with its adjoint
gradient needs, and does not start when that exceeds the memory limit the device reports.
`tecton check --estimate` prints the same without running.

## Why

Today a study that does not fit is killed by the system part-way, with no message (ConOps,
section 6.2, last row). The owner's machines are short of memory.

## What does not change

No result. The estimate compiles the physics gradient once more, which costs seconds;
`--no-estimate` skips it and `--force` starts regardless.
