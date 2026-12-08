# Gate G1: Requirements review

Stands for the System Requirements Review of NASA/SP-2016-6105 (SEMP section 5.7).

| | |
| :--- | :--- |
| Status | passed |
| Opened | 2026-12-08 |
| Signed by | Project owner, 2026-12-08 |

## What is reviewed

- [`../CONOPS.md`](../CONOPS.md)
- [`../requirements/system.yaml`](../requirements/system.yaml)
- [`../requirements/validation.yaml`](../requirements/validation.yaml)
- [`../icd/`](../icd/)
- [`../risks.md`](../risks.md)

## Checklist for the project owner

- [x] The needs, goals and objectives in the ConOps (section 3.1) say what you want. NGO-3 and
      NGO-4 were derived, not stated by you.
- [x] Every requirement states something you want to hold. None was invented: each cites the
      existing rule it came from.
- [x] Every numeric threshold is the one you intend (1e-5 curvature, 1e-4 and 1e-3 gradients,
      0.05 Eikonal band, 16 GB at 48 cubed, 1% constraint violation).
- [x] The deviation recorded in TEC-ADJ-004 (the spectral constraint assembles a matrix) is
      acceptable for now.
- [x] The validation matrix reflects the state of the studies as you know it.
- [x] The risk levels match your judgement.
- [x] The list of candidate decisions in [`../decisions/README.md`](../decisions/README.md)
      misses nothing you consider a mathematical choice.

## Findings

None. The owner approved the gate as presented, including the derived expectations NGO-3 and NGO-4
and the recorded deviation of TEC-ADJ-004.
