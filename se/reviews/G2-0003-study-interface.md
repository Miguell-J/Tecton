# Gate G2: Design of change 0003, study file and command line

Stands for the Preliminary and Critical Design Reviews of NASA/SP-2016-6105 (SEMP section 5.7).

| | |
| :--- | :--- |
| Status | passed |
| Opened | 2026-12-08 |
| Signed by | Project owner, 2026-12-08 |

## What is reviewed

- [`../../changes/0003-study-interface/proposal.md`](../../changes/0003-study-interface/proposal.md)
- [`../../changes/0003-study-interface/design.md`](../../changes/0003-study-interface/design.md)

Slice A of the change (moving the study assembly into `tecton.study`) moves code without editing
it and was carried out before this gate. Slices B and C wait for it.

## Checklist for the project owner

- [x] The sketch of the study file reads the way you would want to state a study.
- [x] Point 1: regions are named by coordinates (`on: {x: 0.0}`), not by face names.
- [x] Point 2: the study file covers the three physics modules with their built-in objectives
      and constraints; anything beyond stays a Python script.
- [x] Point 3: the six example scripts stay as baseline evidence; study files are added next to
      them with equivalence tests.
- [x] The three sub-points of DR-0003 left open (no override of the reference scales,
      dimensionless regularisation weights, SI values only) are acceptable for a first version.

## Findings

None. The owner approved the design and the three points as proposed.
