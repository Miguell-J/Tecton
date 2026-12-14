# Systems Engineering Management Plan

Outline after NASA/SP-2016-6105, Appendix J, tailored. Sections that do not apply to a
single-team software project are kept as one line so the tailoring is visible.

## 1.0 Purpose and scope

This plan states how Tecton is engineered: which processes run, which gates a change passes,
and who decides what. It covers the code in `src/`, the examples, the tests, the formal proofs
and the documents in this repository. It does not cover the science of any particular study
made with Tecton.

## 2.0 Applicable documents

- NASA Systems Engineering Handbook, NASA/SP-2016-6105 (process model and outlines).
- `docs/SPEC_MATH.tex` (mathematical baseline) and `docs/ERRATA.md` (deviations from it).
- `CLAUDE.md` (working rules for implementation).

## 3.0 Technical summary

### 3.1 System description

Tecton is a multiphysics geometric optimisation engine. A neural signed distance function
defines a shape, differentiable PDE solvers evaluate its physical performance, the adjoint
method gives the gradient at a memory cost independent of solver iterations, and an Augmented
Lagrangian enforces engineering constraints. It runs in two and three dimensions.

### 3.2 System structure

| Element | Location | Responsibility |
| :--- | :--- | :--- |
| Geometry core | `src/tecton/geom/` | Neural SDF, phase projection, curvature, connectivity, export |
| Physics contract and adjoint | `src/tecton/physics/{base,materials,adjoint,coupler}.py` | Module contract, material laws, implicit differentiation, coupling |
| Physics modules | `src/tecton/physics/modules/` | Diffusion, linear elasticity, Stokes and Navier-Stokes with Brinkman penalisation |
| Optimiser | `src/tecton/optim/` | Augmented Lagrangian, continuation, training loop, checkpoints |
| Utilities | `src/tecton/utils/` | Grid, finite element kernels, plotting, VTK export |
| Studies | `examples/`, `notebooks/` | Application problems and acceptance checks |
| Formal proofs | `lean/` | Machine-checked consistency of the specification |

### 3.3 Product integration

Elements integrate through two interfaces, each with an interface control document:
the physics module contract ([ICD-001](icd/ICD-001-physics-module.md)) and the run artefacts
written to disk ([ICD-002](icd/ICD-002-run-artifacts.md)).

### 3.4 Planning context

Phases 0 to 4 of `docs/PLAN.md` are complete. Work now proceeds in blocks, each closed by a
gate (section 5.7). The first block is engineering infrastructure and contains no mathematical
change.

### 3.5 Boundary of the technical effort

Inside: the engine, its verification, its documentation, a command-line interface and a user
interface. Outside: third-party libraries (JAX, Equinox, Optax, SciPy), the hardware, and the
correctness of results obtained by users with their own problem definitions.

### 3.6 Cross references

See [`README.md`](README.md) in this folder for the map between existing documents and this
layer.

## 4.0 Technical effort integration

### 4.1 Responsibility and authority

| Role | Authority |
| :--- | :--- |
| Project owner | Approves requirements, every mathematical decision, and every gate. |
| Implementer (human or AI assistant) | Proposes changes, writes code and evidence. Does not take mathematical decisions. |

### 4.2 Contractor integration

Not applicable.

### 4.3 Analytical tools that support integration

GitHub Actions (continuous integration), pytest, ruff, mypy, coverage, Lean 4 with Mathlib.

## 5.0 Common technical processes implementation

All 17 common technical processes of the handbook apply. The table states how each one is
implemented here.

| Handbook process | Implementation in Tecton |
| :--- | :--- |
| 4.1 Stakeholder Expectations Definition | [`CONOPS.md`](CONOPS.md) |
| 4.2 Technical Requirements Definition | [`requirements/system.yaml`](requirements/system.yaml), written by the rules of section 5.1 |
| 4.3 Logical Decomposition | Section 3.2 above; one capability spec per element in `specs/` |
| 4.4 Design Solution Definition | `design.md` of each change in `changes/` |
| 5.1 Product Implementation | Code under `src/`, following `CLAUDE.md` |
| 5.2 Product Integration | Interface control documents; coupled tests in `tests/test_multiphysics.py` |
| 5.3 Product Verification | Section 5.2 below |
| 5.4 Product Validation | [`requirements/validation.yaml`](requirements/validation.yaml); full example runs |
| 5.5 Product Transition | Tagged releases with changelog and reproduction manifest |
| 6.1 Technical Planning | This plan |
| 6.2 Requirements Management | Section 5.3 below |
| 6.3 Interface Management | [`icd/`](icd/) |
| 6.4 Technical Risk Management | [`risks.md`](risks.md) |
| 6.5 Configuration Management | Section 5.4 below |
| 6.6 Technical Data Management | Run artefacts per ICD-002; CI evidence artefacts |
| 6.7 Technical Assessment | Gates, section 5.7 below |
| 6.8 Decision Analysis | [`decisions/`](decisions/), section 5.5 below |

### 5.1 Writing requirements

Rules taken from Appendix C of the handbook.

- "Shall" states a requirement, "will" a fact or declaration of purpose, "should" a goal.
- A requirement states what is needed, not how. One thought per requirement.
- Every requirement has a unique identifier (`TEC-<AREA>-<NNN>`), a rationale and a source.
- No unverifiable terms such as "adequate", "robust" or "easy".
- An open value is written as a best estimate marked TBR, with who resolves it and by when.

### 5.2 Verification

Every requirement names one of the four methods of the handbook.

| Method | Meaning here | Typical evidence |
| :--- | :--- | :--- |
| Test | The product is run and detailed data is compared with the requirement. | A pytest test with a numeric threshold |
| Analysis | Mathematical reasoning predicts compliance. | A Lean theorem; a derivation in `docs/` |
| Demonstration | The product is shown to do the thing, with less detailed data than a test. | An example that runs end to end |
| Inspection | The product is examined. | Code review against a rule; a lint rule |

Verification answers "was it built right?". Validation answers "was the right thing built?"
and is recorded separately: a study can pass every unit test and still produce a part that is
in several disconnected pieces.

### 5.3 Requirements management

Requirements live in YAML so that a tool can read them. Each test that verifies a requirement
carries its identifier. The continuous integration run builds the verification matrix from the
two and fails when a requirement has no evidence or an identifier is unknown (arrives with the
traceability stage).

### 5.4 Configuration management

- The `main` branch is the single line of development. Every push runs the CI.
- A baseline is a git tag plus the list of test outcomes at that tag, stored in `se/baseline/`.
  The first baseline is `v0.1.0-baseline`.
- `docs/SPEC_MATH.tex` is under configuration control and is not edited. Deviations are logged
  in `docs/ERRATA.md`.
- `lean/SpecVerification.lean` is identified by its SHA-256 hash, recorded in `docs/ERRATA.md`.

### 5.5 Change classes and mathematical consent

Every change declares one class.

| Class | Definition | What it needs before merging |
| :--- | :--- | :--- |
| M0, neutral | No computed number changes. Renames, documents, CI, packaging. | CI green and no regression against the baseline. |
| M1, numerical | Same mathematics, different arithmetic. Each solve moves within its tolerance. A complete study amplifies any such perturbation, as it amplifies the difference between two machines: the optimisation follows another path and can end on a visibly different design of comparable quality (change 0007, `findings.md`). | A decision record approved by the project owner. |
| M2, formulation | The problem being solved changes: a tolerance policy, a constraint, a discretisation, an objective. | A decision record approved by the project owner, and an entry in `docs/ERRATA.md` if the baseline specification is affected. |

A decision record explains the options and their consequences in plain language before any
notation. The implementer does not choose between mathematical alternatives; the implementer
prepares the choice.

### 5.6 Technical risk management

Each risk is recorded as a scenario, its likelihood and its consequence, following the risk
triplet of handbook section 6.4. The register is reviewed at every gate.

### 5.7 Technical assessment: gates

The life-cycle reviews of the handbook are combined for a small project, as its section
3.11.4.3 permits, into four gates. The project owner signs each one in `se/reviews/`.

| Gate | Handbook reviews it stands for | Passed when |
| :--- | :--- | :--- |
| G1 Requirements | SRR | The owner has read and approved the requirements and the ConOps. |
| G2 Design | PDR and CDR, per change | The change's `design.md` is approved; every M1 or M2 item has an approved decision record. |
| G3 Acceptance | TRR and SAR | CI is green, there is no regression against the baseline, the verification matrix has no gap. |
| G4 Release | ORR | A version is tagged with changelog and reproduction manifest. |

## 6.0 Technology insertion

New numerical methods (for example a multigrid preconditioner) enter as M1 or M2 changes and
are assessed in their decision record.

## 7.0 Additional SE functions and activities

### 7.1 System safety

Not applicable to the software itself. A part designed with Tecton is to be checked by its
user with an independent analysis before manufacture.

### 7.2 Engineering methods and tools

See section 4.3.

### 7.3 Specialty engineering

Numerical analysis and formal verification, covered by sections 5.2 and 5.5.

### 7.4 Technical performance measures

Tracked at every gate. Values are recorded once the corresponding measurement exists.

| Measure | Why it matters |
| :--- | :--- |
| Requirements with linked evidence, as a fraction of all requirements | Completeness of verification |
| Line and branch coverage of `src/` and `examples/` | Reach of the tests |
| Krylov iterations per solve at fixed resolution | Solver scalability |
| Peak memory of one adjoint gradient at 48 cubed | Fitness for a 16 GB GPU |
| Validation cases accepted, as a fraction of all cases | Quality of complete studies |

### 7.5 Heritage

The code of phases 0 to 4, tagged `v0.1.0-baseline`.

### 7.6 Other

None.

## 8.0 Integration with the project plan and technical resource allocation

The development machine has little free memory and disk. Tests therefore run in GitHub
Actions, not locally, and full studies run on a GPU service.

## 9.0 Compliance matrices

The requirements verification matrix is generated from `requirements/system.yaml` and the
test markers (traceability stage).
