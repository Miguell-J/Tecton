# 0014: Tasks

- [x] Section 9 in DR-0002 to DR-0006; decision recorded in DR-0007
- [x] DR-0008 proposed; decided on 2026-12-23, alternative A
- [x] TEC-ADJ-004 reworded; TEC-ADJ-010 added with its scenarios; ICD-001 and ICD-003
- [x] Messages by origin; tests of the degenerate right-hand sides and of rounding in units
- [x] CI green, no regression; PDFs built
- [x] Status set to accepted

## Evidence

First CI run 51353428947 on commit dbb7a81: one type error, and one test failed. A diagnostic that is a
constant reached the message as a Python boolean, for which `~` is deprecated. Corrected in the code
(`jnp.logical_not`); no test was changed.

CI run 51356379364 on commit 784ed08: lint and type check; 306 fast and 19 slow tests passed; no
regression against the baseline (282 and 19). Verification matrix: 52 requirements, 51 hold, 1 recorded
deviation (TEC-ADJ-004).

Run 51353428816 of `Decision records` built the seven records; no unresolved reference; DR-0007 was
looked at page by page. The final text of DR-0008 is built by run 51356379343.
