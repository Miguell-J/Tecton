# 0016: Tasks

- [x] Example, figures and animation
- [x] Smoke tests in 2D and 3D; test of the drawn faces
- [x] Requirement TEC-VIB-009 and its scenario
- [x] Full studies, three seeds, 2D and 3D; verdicts in `evidence/`
- [x] Validation cases TEC-VAL-008 and TEC-VAL-009 in `se/requirements/validation.yaml`
- [x] CI green, no regression
- [x] Status set to accepted

## Evidence

[`evidence/studies.md`](evidence/studies.md), workflow `Validation`, run 51369474110: 2D and 3D, three seeds each, all
accepted. No false mode at any outer iteration.

CI run 51377310968 on commit dbc4b0d: lint and type check; 370 fast and 24 slow tests passed; no regression against
the baseline. Verification matrix: 66 requirements, 65 hold, 1 recorded deviation (TEC-ADJ-004).
