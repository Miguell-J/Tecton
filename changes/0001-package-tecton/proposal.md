# 0001: Single import package `tecton`

| | |
| :--- | :--- |
| Class | M0 (neutral) |
| Status | accepted, 2026-12-08 |
| Opened | 2026-12-08 |
| Decision | [DR-0001](../../se/decisions/DR-0001-engineering-organisation.md), item 4 |
| Risk addressed | R-10 |
| Requirements | TEC-PKG-001, TEC-PKG-002 (new) |

## What

Move the four top-level packages `geom`, `optim`, `physics` and `utils` under one package,
`tecton`. Imports change from `from physics.adjoint import ...` to
`from tecton.physics.adjoint import ...`.

## Why

A package called `utils` or `physics` collides with any other package of the same name in the
same environment, and the installed names say nothing about where the code comes from.

## What does not change

No function, class, argument, default or number. Test identifiers stay the same, so the baseline
comparison applies unchanged.

## Out of scope

The public interface for defining a study, the command line and the declarative study file. They
are the next change.
