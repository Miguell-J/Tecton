# Gate G4: Release v0.3.0

Stands for the Operational Readiness Review of NASA/SP-2016-6105 (SEMP section 5.7).

| | |
| :--- | :--- |
| Status | passed |
| Date | 2026-12-08 |
| Signed by | Project owner, who closed block 1 on 2026-12-08 |

## Checklist

- [x] Every change in the release is accepted: 0003, 0004.
- [x] Every change is class M0. The decisions behind change 0003 are recorded: DR-0003, gate G2.
- [x] CI is green on the tagged commit (run 48102825337, commit 938db4a).
- [x] No regression against `v0.1.0-baseline`: 239 fast and 18 slow tests pass.
- [x] The requirements verification matrix has no gap: 39 requirements, 37 hold, 1 deviation, 1 open.
- [x] Dependency versions are pinned in `constraints.txt`, PyYAML included.

## Known limitations at this release

- The study file covers linear elasticity only (ICD-003, known limits).
- The six example scripts do not write a reproduction manifest.
- Two validation cases are rejected and two were never run (`requirements/validation.yaml`).
- `constraints.txt` describes Linux with Python 3.13 only.
