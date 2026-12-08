# Gate G4: Release v0.2.0

Stands for the Operational Readiness Review of NASA/SP-2016-6105 (SEMP section 5.7).

| | |
| :--- | :--- |
| Status | passed |
| Date | 2026-12-08 |
| Signed by | Project owner, who asked for the release on 2026-12-08 |

## Checklist

- [x] Every change in the release is accepted: 0001, 0002.
- [x] Every change is class M0; no decision record was needed.
- [x] CI is green on the tagged commit (run 48085163019, commit 74519b2).
- [x] No regression against `v0.1.0-baseline`: 239 fast and 18 slow tests pass.
- [x] The requirements verification matrix has no gap: 34 requirements, 32 hold, 1 deviation, 1 open.
- [x] The changelog names the breaking change (imports now start with `tecton`).
- [x] Dependency versions are pinned in `constraints.txt`.

## Known limitations at this release

- Run artefacts do not yet record code version, dependency versions or command (ICD-002, known gaps).
- Two validation cases are rejected and two were never run (`requirements/validation.yaml`).
- `constraints.txt` describes Linux with Python 3.13 only.
