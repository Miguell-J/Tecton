# DR-0001: Engineering organisation of the repository

| | |
| :--- | :--- |
| Status | approved |
| Class | M0 |
| Date | 2026-12-08 |
| Approved by | Project owner, 2026-12-08 |
| Requirements affected | none |

## In plain language

The project gets a written engineering structure before any further numerical work. Nothing
that Tecton computes changes.

## Context

Phases 0 to 4 are complete. The repository had no continuous integration, no release, and no
single place stating what the system must do and how each claim is proven. The rules existed,
spread over `CLAUDE.md`, `README.md` and the test thresholds.

## Decision

1. Organise the repository as a hybrid of the NASA Systems Engineering Handbook (system layer
   in `se/`) and a spec-driven layout (`specs/` per capability, `changes/` per change).
2. Write the system documents in English.
3. Work directly on `main`, with every push checked by continuous integration.
4. Rename the installed packages to a single package `tecton`.
5. Take no mathematical decision without the owner's consent; classify every change as M0, M1
   or M2 and require an approved decision record for M1 and M2.

## Verification

Each M0 change is accepted when the CI is green and `tools/baseline.py check` reports no
regression against `se/baseline/`.
