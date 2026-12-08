# Gate G3: Acceptance of block 1, engineering infrastructure

Stands for the Test Readiness and System Acceptance Reviews of NASA/SP-2016-6105 (SEMP section 5.7).

| | |
| :--- | :--- |
| Status | passed |
| Opened | 2026-12-08 |
| Signed by | Project owner, 2026-12-08 |

## Exit criteria of block 1 (from `../ROADMAP.md`)

| Criterion | State | Evidence |
| :--- | :--- | :--- |
| Every change of the block is accepted | met | changes 0001, 0002, 0003 |
| CI green, no regression against `v0.1.0-baseline` | met | CI run 48099143378, commit b326e37 |
| The requirements verification matrix has no gap | met | same run: 39 requirements, 1 deviation (TEC-ADJ-004), 1 open (TEC-ARC-001) |
| Every run artefact records code version, dependency versions, seed and command | partly met | true for study-file runs (TEC-STF-004); the six example scripts are unchanged and do not |
| `tecton run` reproduces the accepted validation cases from a study file | partly met | linear elasticity only: the MBB beam, by an equivalence test. The Stokes obstacle and the fluid-structure case are not expressible in format version 1 |

## For the project owner

- [x] Block 1 closes with the two criteria partly met, and extending the study file to diffusion,
      flow and coupled studies becomes a change of a later block; **or** the format is extended
      before the block closes.
- [x] The open requirement TEC-ARC-001 (no application names in the engine, not yet checked by a
      tool) may stay open into block 2.

## Findings

The owner closed block 1 with the two criteria partly met. Extending the study file to diffusion,
flow and coupled studies, and the manifest in the example scripts, move to block 5 (stage 5b),
where the user interface needs them. TEC-ARC-001 stays open into block 2.
