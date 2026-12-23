# 0018: Tasks

- [x] Requirements TEC-VIB-013 and 014; scenarios in `specs/vibration/spec.md`
- [x] Module and tests
- [x] Reduced and full curves compared on the designs of the studies of change 0016
- [x] CI green, no regression
- [x] Status set to accepted

## Evidence

[`evidence/curves.md`](evidence/curves.md): twelve final designs, 72 frequencies; the error is below the bound in all. The
57 points marked as trusted have errors up to 0.6 %. The prototype is in [`evidence/prototype.txt`](evidence/prototype.txt).

CI run 51377310968 on commit dbc4b0d: lint and type check; 370 fast and 24 slow tests passed; no regression against
the baseline. Verification matrix: 66 requirements, 65 hold, 1 recorded deviation (TEC-ADJ-004).
