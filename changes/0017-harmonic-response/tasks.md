# 0017: Tasks

- [x] Requirements TEC-VIB-010 to 012; scenarios in `specs/vibration/spec.md`
- [x] Module and tests
- [x] Complete studies, three seeds each: least amplitude at one frequency; least material with the amplitude
      limited at two frequencies; validation cases TEC-VAL-010 and TEC-VAL-011
- [x] CI green, no regression
- [x] Status set to accepted

## Evidence

[`evidence/studies.md`](evidence/studies.md), workflow `Validation`, runs 51372625830 and 51372606404: both studies accepted
for the three seeds, in 2D. None was made in 3D.

CI run 51377310968 on commit dbc4b0d: lint and type check; 370 fast and 24 slow tests passed; no regression against
the baseline. Verification matrix: 66 requirements, 65 hold, 1 recorded deviation (TEC-ADJ-004).
