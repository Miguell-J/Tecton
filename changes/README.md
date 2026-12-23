# Changes

Every change to Tecton that is more than a typo goes through a folder here. The folder is the
record of what was asked, what was designed, what was done and how it was shown to work.

## Life of a change

| Step | File | Gate (SEMP 5.7) |
| :--- | :--- | :--- |
| 1. Say what and why, and declare the class M0, M1 or M2 | `proposal.md` | |
| 2. Say how; for M1 and M2, link the approved decision record | `design.md` | G2 Design |
| 3. List the work as checkable tasks | `tasks.md` | |
| 4. Do the work; tick the tasks | code, tests, specs | |
| 5. Record the evidence: CI run, baseline comparison, verification matrix | `tasks.md`, section Evidence | G3 Acceptance |
| 6. Update the affected specs and requirements; set the status to accepted | `proposal.md` | |

Folders are numbered in order of opening: `NNNN-short-name/`. An accepted change stays in place
as history.

## Rules

- The class decides what a change needs before it merges (SEMP section 5.5). An M0 change needs
  a green CI with no regression against the baseline. An M1 or M2 change also needs a decision
  record approved by the project owner.
- A change that turns out to alter computed numbers is no longer M0. It stops and is reclassified.
- New behaviour comes with a requirement, a scenario and a test, in that order.

| Change | Title | Class | Status |
| :--- | :--- | :--- | :--- |
| [0001](0001-package-tecton/proposal.md) | Single import package `tecton` | M0 | accepted |
| [0002](0002-release-v0.2.0/proposal.md) | Release v0.2.0 | M0 | accepted |
| [0003](0003-study-interface/proposal.md) | Study interface, study file and command line | M0 | accepted (format version 1: linear elasticity) |
| [0004](0004-release-v0.3.0/proposal.md) | Release v0.3.0 | M0 | accepted |
| [0005](0005-multigrid-measurement/proposal.md) | Measurement of multigrid preconditioners | M0 | accepted |
| [0006](0006-elastic-multigrid-option/proposal.md) | Multigrid preconditioner for elasticity and diffusion, as an option | M0 as delivered | accepted |
| [0007](0007-multigrid-default/proposal.md) | Multigrid as the default preconditioner | **M1** | accepted |
| [0008](0008-memory-estimate/proposal.md) | Memory estimate before a study starts | M0 | accepted |
| [0009](0009-manifest-in-examples/proposal.md) | Reproduction manifest in the example scripts | M0 | accepted |
| [0010](0010-flow-coupled-forces/proposal.md) | Flow with coupled forces: transfers and verification | M0 | accepted (TEC-FLW-003 met later, by change 0011) |
| [0011](0011-solver-acceptance-rules/proposal.md) | One acceptance rule for both solves; fixed reference for the Newton target | **M2** | accepted |
| [0012](0012-solver-tolerance/proposal.md) | Solver tolerance 1e-8 in double precision | **M2** | accepted |
| [0013](0013-vibration-measurement/proposal.md) | Measurement for the vibration decision (DR-0007) | M0 | accepted |
| [0014](0014-decision-revisions/proposal.md) | Revision of the decisions; a lost solve names its origin | M0 | accepted |
| [0015](0015-modal-analysis/proposal.md) | Modal analysis: mass, natural frequencies, derivative, false modes | **M2** | accepted |
| [0016](0016-vibration-studies/proposal.md) | Complete vibration studies in 2D and 3D | M0 | accepted |
| [0017](0017-harmonic-response/proposal.md) | Harmonic response and its gradient | **M2** | accepted |
| [0018](0018-reduced-response/proposal.md) | Reduced response for curves over many frequencies | **M2** | accepted |
| [0019](0019-cost-and-robustness/proposal.md) | Cost of the vibration analyses, robustness of the multigrid, warm start again | M0 | accepted |
| [0020](0020-damping-measurement/proposal.md) | Measurement for the damping decision | M0 | accepted |
| [0021](0021-damped-response/proposal.md) | Harmonic response with damping | **M2** | in progress: implemented and tested, studies not evaluated |
