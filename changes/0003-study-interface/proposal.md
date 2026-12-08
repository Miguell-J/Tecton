# 0003: Study interface, study file and command line

| | |
| :--- | :--- |
| Class | M0 (neutral) |
| Status | in progress: slice A done, slices B and C wait for gate G2 |
| Opened | 2026-12-08 |
| Decision | [DR-0003](../../se/decisions/math/H-units/H1-reference-scales/DR-0003-units.tex), alternative B |
| Risks addressed | R-09; the known gaps of ICD-002 |
| Requirements | to be added with slices B and C |

## What

Give Tecton a public way to define and run a study, in three slices.

| Slice | Content | State |
| :--- | :--- | :--- |
| A | The assembly of a study moves from `examples/common.py` into the library as `tecton.study`. The example scripts keep working unchanged. | done |
| B | Every run writes a reproduction manifest: code version, commit, dependency versions, seed, command. | after G2 |
| C | A declarative study file, the command `tecton run study.yaml`, and units by DR-0003. | after G2 |

## Why

A study can today only be written as a Python script that reaches into the library through a path
insertion. There is no stable interface for a user, for the command line or for the user
interface to build on, and a result file does not say which code produced it.

## What does not change

No computed number. Slice A moves code without editing it; the example scripts import the same
names from the same place. Slice C, by DR-0003 alternative B, hands the solver the same
dimensionless numbers it receives today.
