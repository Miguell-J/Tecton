# Systems engineering layer

This folder holds what Tecton is for, what it must do, and how each claim is proven.
It follows the NASA Systems Engineering Handbook (NASA/SP-2016-6105), tailored for a small
software project as the handbook allows (section 3.11: "many of the plans can be described in
just a few paragraphs or pages").

The repository is organised in three layers that change at different speeds.

| Layer | Folder | Changes | Answers |
| :--- | :--- | :--- | :--- |
| System | `se/` | rarely | What is the system for, what shall it do, how is that proven? |
| Capability specs | `specs/` | with each capability | How does each capability behave, scenario by scenario? |
| Changes | `changes/` | with each change | What is being changed, why, and with what evidence? |

A capability spec is written when its capability is first changed; until then the capability
is described by its requirements and by the documents in `docs/`.

## Contents

| File | Purpose | Handbook reference |
| :--- | :--- | :--- |
| [`ROADMAP.md`](ROADMAP.md) | Where the project stands, what comes next, how to continue | Section 6.1 |
| [`SEMP.md`](SEMP.md) | How the work is done: processes, gates, change classes | Appendix J |
| [`CONOPS.md`](CONOPS.md) | Who uses Tecton and in which scenarios | Appendix S |
| [`requirements/system.yaml`](requirements/system.yaml) | "Shall" statements with verification method and evidence | Appendices C, D |
| [`requirements/validation.yaml`](requirements/validation.yaml) | Acceptance of complete studies | Appendix E |
| [`icd/`](icd/) | Interface control documents | Appendix L |
| [`risks.md`](risks.md) | Risk register | Section 6.4 |
| [`decisions/`](decisions/) | Decision records, including every mathematical decision | Section 6.8 |
| [`reviews/`](reviews/) | Gate checklists | Section 6.7 |
| `baseline/` | Test outcomes of the tagged baseline, compared on every CI run | Section 6.5 |

## Relation to the existing documents

| Existing document | Role in this layer |
| :--- | :--- |
| `docs/SPEC_MATH.tex` | Mathematical baseline. Configuration-controlled: it is not edited. |
| `docs/ERRATA.md` | Deviation log against the mathematical baseline. |
| `docs/PLAN.md` | Development phases 0 to 4 (completed). |
| `CLAUDE.md` | Working rules. Its sections 2 to 5 are the source of most requirements here. |
| `lean/SpecVerification.lean` | Verification by analysis (formal proof). |
| `docs/VALIDACAO_LOCAL.md` | Validation record of the full example runs. |
