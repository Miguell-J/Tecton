# Concept of Operations

Outline after NASA/SP-2016-6105, Appendix S, tailored. Status: approved at gate G1 on
2026-12-08; scope extended by the project owner on 2026-12-23 (NGO-6 and section 3.5).

## 1.0 Introduction

### 1.1 Project description

Tecton finds the shape of a part that performs best under physical laws and engineering
constraints. The user states where material may exist, which physics act on it, what to
minimise and which limits to respect. Tecton returns a geometry, the fields on it, and a
record of how well each limit is met.

### 1.2 Overview of the envisioned system

Today Tecton is a research code driven by example scripts. The envisioned system is an
engineering and scientific tool: a library with a stable interface, a command line that runs a
study from a declarative file, and a user interface to set up studies, watch them converge and
inspect results in 2D and 3D.

## 2.0 Documents

Applicable: `docs/SPEC_MATH.tex`, `docs/ERRATA.md`, [`SEMP.md`](SEMP.md).
Reference: `docs/PLAN.md`, `docs/VALIDACAO_LOCAL.md`.

## 3.0 Description of the envisioned system

### 3.1 Needs, goals and objectives

| Identifier | Expectation | Source |
| :--- | :--- | :--- |
| NGO-1 | Reach industrial and production use as an engineering and scientific tool. | Project owner, 2026-12-08 |
| NGO-2 | No mathematical decision is taken without the owner's consent, and each one is explained in plain language. | Project owner, 2026-12-08 |
| NGO-5 | Autonomous research runs only with the owner's authorisation, and everything it does is auditable and reported in a form a person can read. | Project owner, 2026-12-08 |
| NGO-3 | Results are reproducible: the same inputs, code version and seed give the same accepted or rejected verdict. | Derived from NGO-1; confirmed at G1 |
| NGO-6 | Cover the physics that was outside the scope: phenomena that vary in time, including vibration; turbulence, compressible flow and free surfaces; large deformation, plasticity and contact; magnetic induction; the effect of the deformed structure on the flow. | Project owner, 2026-12-23 |
| NGO-4 | A study that ends is either accepted against explicit criteria or rejected with the reason. | Derived from README.md acceptance tables; confirmed at G1 |

### 3.2 Overview of the system and key elements

See [`SEMP.md`](SEMP.md), section 3.2.

### 3.3 Interfaces

- Physics module contract: [ICD-001](icd/ICD-001-physics-module.md).
- Run artefacts on disk: [ICD-002](icd/ICD-002-run-artifacts.md).
- Planned: declarative study file and command line (packaging stage).

### 3.4 Modes of operation

| Mode | Purpose | Present form |
| :--- | :--- | :--- |
| Miniature | Check that a study runs end to end in seconds. Convergence is not assessed. | `--smoke` |
| Reduced | A coarse study on a laptop CPU. | `--quick` |
| Full | The study at its intended resolution. | default |
| Resumed | Continue an interrupted study from its last completed outer iteration. | `--resume-dir` |

### 3.5 Proposed capabilities

Present: geometry by neural signed distance function in 2D and 3D; diffusion, linear elasticity
and incompressible laminar flow with Brinkman penalisation, alone or coupled, all steady; volume,
connectivity and stress constraints; export to STL, OBJ and VTK.

Planned (NGO-6): the phenomena of block 7 of the [roadmap](ROADMAP.md). None of them exists yet. Each
enters as a module under ICD-001 or as an extension of the solver contract, with its own decision
record, an exact or published reference solution, and an adjoint gradient checked against finite
differences.

## 4.0 Physical environment

| Environment | Constraint |
| :--- | :--- |
| Laptop CPU with little free memory | Miniature and reduced modes; one test file per process. |
| Cloud notebook with a 16 GB GPU | Full 2D and 3D studies; sessions end without notice. |
| GitHub Actions runner | Tests and static checks on every push. |

## 5.0 Support environment

Python with JAX, Equinox and Optax. Lean 4 with Mathlib for the formal proofs. Results are
inspected with Matplotlib figures, PyVista or ParaView.

## 6.0 Operational scenarios

### 6.1 Nominal conditions

1. **Run a study.** An engineer selects a study, sets resolution and volume fraction, runs it,
   and reads the acceptance table, the convergence figure and the exported geometry.
2. **Add a physical phenomenon.** A method developer writes one module that implements
   ICD-001 and one test that compares its adjoint gradient with finite differences.
3. **Reproduce a result.** A researcher checks out a tagged version, runs the same study with
   the same seed and compares the summary file.
4. **Change the engine.** An implementer opens a change, declares its class (M0, M1 or M2),
   and passes the gates of the SEMP.

### 6.2 Off-nominal conditions

| Condition | Present behaviour | Reference |
| :--- | :--- | :--- |
| A linear solve does not reach its tolerance. | The state is poisoned with NaN and the run stops with a message. | TEC-ADJ-005 |
| A non-finite loss or gradient appears. | The run stops, names the quantity and keeps the last finite model. | TEC-OPT-004 |
| A coupled fixed point diverges. | Non-convergence is reported; no state is returned as valid. | TEC-PHY-008 |
| The session is lost mid-run. | The run resumes from the last completed outer iteration. | TEC-OPT-005 |
| The design ends in several pieces. | The acceptance table marks the study rejected. | TEC-VAL-001 |
| Memory is exhausted. | The process is killed by the system. No estimate is given beforehand. | Risk R-06 |

## 7.0 Impact considerations

### 7.1 Environmental impacts

Not applicable.

### 7.2 Organisational impacts

The owner approves requirements, mathematical decisions and gates, which adds review time to
each block of work.

### 7.3 Scientific and technical impacts

A design produced by Tecton is a proposal. It is to be confirmed by an independent analysis
before it is manufactured.

## 8.0 Risks and potential issues

See [`risks.md`](risks.md).
