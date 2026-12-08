# Gate G1: Requirements review

Stands for the System Requirements Review of NASA/SP-2016-6105 (SEMP section 5.7).

| | |
| :--- | :--- |
| Status | open |
| Opened | 2026-12-08 |
| Signed by | |

## What is reviewed

- [`../CONOPS.md`](../CONOPS.md)
- [`../requirements/system.yaml`](../requirements/system.yaml)
- [`../requirements/validation.yaml`](../requirements/validation.yaml)
- [`../icd/`](../icd/)
- [`../risks.md`](../risks.md)

## Checklist for the project owner

- [ ] The needs, goals and objectives in the ConOps (section 3.1) say what you want. NGO-3 and
      NGO-4 were derived, not stated by you.
- [ ] Every requirement states something you want to hold. None was invented: each cites the
      existing rule it came from.
- [ ] Every numeric threshold is the one you intend (1e-5 curvature, 1e-4 and 1e-3 gradients,
      0.05 Eikonal band, 16 GB at 48 cubed, 1% constraint violation).
- [ ] The deviation recorded in TEC-ADJ-004 (the spectral constraint assembles a matrix) is
      acceptable for now.
- [ ] The validation matrix reflects the state of the studies as you know it.
- [ ] The risk levels match your judgement.
- [ ] The list of candidate decisions in [`../decisions/README.md`](../decisions/README.md)
      misses nothing you consider a mathematical choice.

## Findings

To be filled in during the review.
