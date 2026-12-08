# 0002: Release v0.2.0

| | |
| :--- | :--- |
| Class | M0 (neutral) |
| Status | accepted, 2026-12-08 |
| Opened | 2026-12-08 |
| Risk addressed | R-07 |
| Requirements | none new |

## What

Tag the engineering infrastructure as version 0.2.0: pin the dependency versions used by CI,
write the changelog, set the version number.

## Why

The package rename breaks imports, so the version must change. Unpinned dependencies make a
green run today no promise for tomorrow.

## What does not change

No computed number. The pinned versions are the ones the baseline was recorded with.
