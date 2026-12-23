# Roadmap and hand-over

This is the technical plan of Tecton (NASA/SP-2016-6105, section 6.1, Technical Planning). It
says where the project stands, what comes next and in which order, and what each block needs
before it starts and before it closes. It is written so that any implementer, human or AI, can
continue the work without the conversation in which it was planned.

Update this file whenever a block opens or closes, a change is accepted, or a decision is taken.

## How to continue

1. Read [`../CLAUDE.md`](../CLAUDE.md) section 0, then [`SEMP.md`](SEMP.md) sections 5.5 and 5.7.
2. Read the section "State" below and take the first item of "Next actions".
3. Open a folder in [`../changes/`](../changes/) for it, declare its class, and follow
   [`../changes/README.md`](../changes/README.md).
4. If the item needs a mathematical decision, prepare the decision record and stop until the
   project owner has decided. Never choose between mathematical alternatives.
5. Close the change with the CI evidence, then update this file.

Standing constraints:

- **Mathematics.** Every change is M0, M1 or M2 (SEMP 5.5). M1 and M2 need a decision record in
  `se/decisions/math/`, in LaTeX, approved by the project owner. The record opens with a
  plain-language explanation; the owner is a mathematician and still wants each choice explained
  as to a person, not assumed.
- **Who runs what.** The project owner runs studies on a GPU himself, so far on Google Colab
  (`notebooks/colab_runner.ipynb`, `notebooks/rodar_gpu.py`), and builds the LaTeX PDFs on another
  machine. The implementer's job is to leave the code, the tests and the tools ready: do not wait
  for a GPU run or a PDF build, and do not treat one as a blocker. Record instead what remains to
  be run, under "To be run by the owner" below. Tests still run in GitHub Actions on every push.
- **Machine.** The development machine has little memory and disk. Do not install JAX or run
  the test suite or a study on it. Tests run in GitHub Actions; a measurement runs as a manually
  started workflow; full studies run on a GPU service.
- **Language.** System documents (`se/`, `specs/`, `changes/`) in English. Code comments,
  docstrings, commit messages and `README.md` stay in Portuguese, as they are.
- **Branch.** Work goes directly to `main`; every push is checked by CI.
- **Reporting.** Tell the owner what was done and what was not, in plain language. A step that
  was skipped or not verified is said to be so.
- **Autonomous research** runs only with the owner's authorisation, is auditable, and is
  reported in a form a person can read (ConOps, NGO-5).

## State

As of 2026-12-23.

| Item | State |
| :--- | :--- |
| Baseline | `v0.3.0-tolerance-baseline` (after the M2 changes 0011 and 0012); outcomes in `se/baseline/`. Before it: `v0.1.0-baseline`, `v0.3.0-multigrid-baseline` |
| Gate G1, requirements | passed 2026-12-08 ([`reviews/G1-requirements.md`](reviews/G1-requirements.md)) |
| Requirements | 72, one of them a recorded deviation (TEC-ADJ-004, whose exception for the coarse level of the multigrid is now written; what is left is the spectral constraint); see the verification matrix of the latest CI run |
| Validation cases | 13; 7 accepted, 2 rejected, 2 never run, 2 not evaluated yet (TEC-VAL-012 and 013, damping) ([`requirements/validation.yaml`](requirements/validation.yaml)) |
| Changes accepted | 0001 to 0020: package, releases `v0.2.0` and `v0.3.0`, study file and command line, multigrid measurement, option and default (M1), memory estimate, manifest in the examples, flow with coupled forces, acceptance rules (M2), tolerance (M2), measurement for vibration, revision of the decisions, modal analysis (M2), vibration studies, harmonic response (M2), reduced response (M2), cost and robustness measurements, measurement for damping |
| Changes in progress | **0021, harmonic response with damping (M2)**: implemented and tested, its two studies not evaluated ([`tasks.md`](../changes/0021-damped-response/tasks.md), "To resume"). The GPU measurements of 0019 wait for the owner |
| Release | `v0.3.0` (block 1 closed) |
| Block in progress | **Block 2, solvers**; stage 7a of block 7, vibration, implemented |
| Decisions taken | DR-0001 engineering organisation; DR-0002 keep the cold start; DR-0003 units by alternative B; DR-0004 multigrid by alternative B; DR-0005 acceptance rules by alternatives B and F; DR-0006 tolerance by alternative B; DR-0007 vibration by C, E, H, L and J, with eight conditions (its section 9); DR-0008 absolute tolerances stay zero (alternative A); DR-0009 damping by A, H and J. DR-0002 to DR-0006 carry revisions ordered by the owner on 2026-12-23 (section 9 of each) |
| Gates passed | G1 requirements; G2 design of change 0003; G3 block 1; G4 releases `v0.2.0` and `v0.3.0` |
| Decisions waiting for the owner | None now. Later: confirming the multigrid default after timing on a GPU (DR-0004); the reference scales of a coupled study (DR-0003, section 5) |
| User interface | Version 3, glass look and a dynamics area, approved by the owner on 2026-12-23: [`../ui/studio-v3/index.html`](../ui/studio-v3/index.html). It shows simulated data. Version 2 is kept as history: [`../ui/prototype/index.html`](../ui/prototype/index.html) |

## Next actions

In order. Each is one change unless stated.

1. **Stage 7a, vibration** (DR-0007, approved with conditions). Five changes; 0017 and 0018 were opened
   after the 2D studies of 0016 were accepted for three seeds, as the owner's condition asks:

   | Change | Content | Class | Closes when |
   | :--- | :--- | :--- | :--- |
   | 0015 | Mass operator and its law; block eigenvalue solver; derivative; detection of false modes (stages 1 to 5 of the owner's programme) | M2 | Bar, beam and symmetric mast against their references; gradient below 1e-4 on 10 cells, with single and double frequencies; residual and orthogonality reported; memory independent of the iterations |
   | 0016 | Complete studies in 2D and in 3D, several seeds, fixed mass; figures and animation of modes (stages 6 and 7) | M0 on top of 0015 | Verdict recorded per seed; a study in which a false mode enters the objective or a constraint is reported as not validated |
   | 0017 | Harmonic response and its sensitivities (stage 8) | M2, in DR-0007 | Needs one accepted study of 0016. Response against the modal sum; gradient below 1e-4 away from a resonance; a near-singular system is reported |
   | 0018 | Order reduction: natural modes and the static state (stage 9) | M2, in DR-0007 | Residual in the full system for every reduced response; trusted range reported; gradient from the full system only |
   | 0019 | Measurements on CPU and GPU (stage 10); multigrid with high contrast and thin members; warm start again | M0 | Compile time, run time, memory and iterations reported apart |

   What is left of the stage:

   - the measurements on a GPU, run by the owner (group `vibracao` of the notebook);
   - decisions of the owner, none urgent: how many seeds make a study accepted (block 3); whether the 1 %
     tolerance of the reduced response is the right one;
   - **damping**, chosen by the owner on 2026-12-23 as the next step, ahead of a constraint on the distance
     to a resonance and of stage 7b. Decided the same day (DR-0009: A, H and J) and implemented in change
     0021. **Next action: evaluate its two studies and close it**; the steps are in
     [`tasks.md`](../changes/0021-damped-response/tasks.md). A constant loss factor (alternative B of
     DR-0009) was offered and not taken up; it can be added beside A.

   Known limits: damping proportional to mass and stiffness only, and no study with it evaluated; the studies are of one problem, at one resolution per dimension, and those of
   the harmonic response in 2D only; the distance to a resonance is checked at the end of a study, not
   along it; float32 and GPU not tried; the study file does not know vibration.
   Meanwhile, prepare the record of stage 7b (time).
2. Work that needs no decision and may run in any order:
   - the study file for diffusion, then for flow (block 5b), so that such a study can be stated in
     YAML; today it needs a Python script on `tecton.study`. The format passes gate G2 first.
     Coupled studies come after: DR-0003, section 5, leaves open how to choose the reference
     scales when two physics share a study, and that is the owner's decision;
   - an example study for each coupling verified in change 0010 (an electromagnetic pump; a
     natural-convection cell), at a size that runs on the Colab queue;
   - the read-only viewer (block 5a); vectorised persistence pairing, if results stay identical,
     and the benchmark suite (block 3).
   - `tools/render_design.py` and the workflow `Gallery` render the exported mesh of the 3D
     example to images; the workflow has not been run.
3. **Block 2 closes** when the records are decided and implemented and the owner has run the
   Colab notebook below; then write the gate review of the block. The implementer does not wait
   for the notebook.

## To be run by the owner

Nothing here blocks the implementer. Everything is one notebook:
**`notebooks/colab_gpu_pesados.ipynb`**, opened in Google Colab with a GPU. With its default
options (`CASOS = bloco2`) it runs the tasks below in this order, resumes after a disconnection,
and writes an index, the logs and a ZIP to Google Drive. `MODO = smoke` runs the whole path in
miniature first. The runner is `notebooks/rodar_gpu.py`.

| Task | Why | Where to look afterwards |
| :--- | :--- | :--- |
| `tempo_solver` | DR-0004 has times on a processor only; its default was switched on that evidence | `tarefas/tempo_solver/*/solver-time.md` |
| `ex02`, `ex02_diagonal` | A full study with each preconditioner on one machine: verdict and time | `comparacao-precondicionador.md` |
| `ex05`, `ex05_diagonal` | The 3D study with each preconditioner; validation case TEC-VAL-007 was never run in full | same file; `tarefas/ex05/*/ex05_summary.json` |
| slow tests | The slow suite on a GPU | the index |
| `ex05_48` | A 3D study at 96 x 48 x 48 cells on a 16 GB GPU: exit criterion of block 2 | state of `ex05_48` in the index |
| `ex03_ns` | Validation case TEC-VAL-004 (Navier-Stokes) was never run in full | `tarefas/ex03_ns/*/ex03_summary.json` |

The group `CASOS = vibracao` is a separate round of the same notebook:

| Task | Why | Where to look afterwards |
| :--- | :--- | :--- |
| `tempo_vibracao` | Stage 10 of DR-0007: time, memory and iterations of the static, modal and harmonic analyses up to 96 x 48 x 48 cells; so far on a processor only | `tarefas/tempo_vibracao/*/vibration-cost.md` |
| `robustez` | DR-0004, section 9: thin members and high contrast up to 96 x 48 x 48 cells | `tarefas/robustez/*/robustness.md` |
| `ex06_32` | A vibration study at twice the resolution of the one accepted, 64 x 32 x 32 cells | `tarefas/ex06_32/*/ex06_summary.json` |

The PDFs of the decision records need no action: the workflow `Decision records` builds all of them
on every push that touches `se/decisions/math/` (artefact `decision-records`). To build them on a
machine with LaTeX, use `latexmk -pdf` with `TEXINPUTS` pointing at `se/decisions/math//`.

The runner was checked without a GPU only as far as the commands it builds; it has not been run
since it was extended on 2026-12-14.

Done since 2026-12-08: block 1 closed and released as `v0.3.0`; in block 2, the multigrid
preconditioner measured (0005), written (0006) and made the default (0007, M1), the memory
estimate before a study (0008), the manifest in the examples (0009), and the coupling transfers with
the verification of the flow module (0010).

## Blocks

Blocks 1 to 6 were planned on 2026-12-08; block 7 was added at the owner's request on 2026-12-23.
The order is deliberate. Solvers come before validation because a study that aborts on a failed
solve cannot be judged for quality. Validation comes before engineering features because there
is no use importing CAD while the reference study still ends in 21 pieces. Autonomous research
comes last because it needs a stable interface and a trustworthy evaluator, which blocks 1 to 3
produce. The read-only user interface of block 5 depends on none of them and may run in parallel.

### Block 1: Engineering infrastructure

**Objective.** A repository in which every claim is traceable to evidence and every change is
classified, reviewed and reproducible.

| Stage | Content | Class | State |
| :--- | :--- | :--- | :--- |
| E1 | CI (lint, types, tests), baseline tag and baseline comparison | M0 | done |
| E2 | System layer: SEMP, ConOps, requirements, ICDs, risks, decisions | M0 | done, G1 passed |
| E3 | Specs layer and change flow; pilot change 0001 | M0 | done; one spec written, the rest on first change |
| E4 | Requirements verification matrix generated and enforced by CI (`tools/rvm.py`) | M0 | done |
| E5a | Single import package `tecton` | M0 | done (change 0001) |
| E5b | Change 0003. Slice A: study assembly in `tecton.study` (done). Slice B: reproduction manifest in every run artefact. Slice C: study file (new ICD-003), command line `tecton run study.yaml`, units by DR-0003 | M0 | done for linear elasticity; other physics not yet in the study file |
| E6 | Release `v0.2.0`: pinned dependencies, changelog, tag | M0 | done (change 0002) |
| E8 | Gate review of the block | | done, G3 passed 2026-12-08 with two criteria partly met |

**Decisions needed.** None mathematical. Gate G2 of change 0003 (format of the study file).

**Exit.** `tecton run` reproduces the accepted validation cases from a study file; every run
artefact records code version, dependency versions, seed and command; G3 and G4 signed.

**Design notes for E5b.** The assembly of a study lives today in `examples/common.py`
(`make_problem`, `init_model`, `density`, acceptance checks, figures) and reaches the library
through a `sys.path` insertion. It moves into the library unchanged in behaviour. The example
scripts become thin callers, so the baseline comparison still applies. The study file is the
same object the user interface edits.

### Block 2: Solvers that finish, at larger scale

**Objective.** Studies do not abort on a marginal solve, and iteration counts stop growing with
resolution. Addresses risks R-01, R-02, R-03 and R-08.

| Work item | Class | Decision record |
| :--- | :--- | :--- |
| Start each linear solve from the previous solution | | DR-0002, decided: not done (measured saving 1.5 to 2 %) |
| Geometric multigrid preconditioner for elasticity and diffusion | M1 | DR-0004, decided and implemented (change 0007); measured: 1 327 iterations to about 50, flat under refinement |
| Policy when a solve misses its tolerance; reference of the Newton target | M2 | DR-0005, decided; change 0011 |
| Tolerance of the solves | M2 | DR-0006, decided; change 0012 |
| Memory estimate before a study starts | M0 | none; done (change 0008) |

**Entry.** Block 1 closed. The warm-start measurement may be made earlier; it changes no result.

**Exit.** (The GPU items are run by the owner; see "To be run by the owner".) The technical performance measure "Krylov iterations per solve at fixed resolution"
(SEMP 7.4) is recorded before and after; a 3D study at 48 cubed completes on the target GPU; a
new baseline is tagged, because M1 changes move the last digits; TEC-VAL-004 and TEC-VAL-007 have
a recorded result.

**Known trap, already analysed.** The Krylov stopping rule is relative to the residual of the
starting point. With a warm start it silently tightens the tolerance and can fall below the
rounding floor. See DR-0002, section 4.2. The coupled fixed-point solver already passes the
previous state and is therefore already subject to this: confirmed for Navier-Stokes in change
0010, and taken to DR-0005.

### Block 3: Connectivity and validation

**Objective.** The rejected studies are accepted, and acceptance means something statistically.
Addresses risks R-04, R-05 and R-11 and the deviation of TEC-ADJ-004.

| Work item | Class | Decision record |
| :--- | :--- | :--- |
| Vectorised persistence pairing; component counting without Python loops | M0 if results are identical, else M1 | to be assessed |
| Spectral constraint without an assembled matrix | M1 or M2 | candidate DR-C05 |
| Default connectivity constraint | M2 | candidate DR-C06 |
| Acceptance statistic over several seeds | M2 | candidate DR-C07 |
| Benchmarks against published values; mesh convergence studies | M0 | none |
| Independent re-analysis of the thresholded final design | M0 | none |

**Exit.** Every case in `requirements/validation.yaml` is accepted or rejected with a recorded
reason, over the agreed number of seeds; a benchmark suite runs in CI on a schedule.

### Block 4: Engineering realism

**Objective.** A study can be stated the way an engineer states it. Addresses risk R-09.

Work items, order to be set by the owner: material library; several load cases; import of CAD
geometry for the design domain and the fixed regions; manufacturing constraints (minimum member
size, symmetry, overhang); stress-constrained studies (`stress_pnorm` exists and no study uses
it); stabilised advection; export to 3MF and STEP.

**Decisions needed.** Each new constraint or discretisation is M2 and gets its own record.

### Block 5: Product

**Objective.** The approved interface works on real data.

| Stage | Content |
| :--- | :--- |
| 5a | Read-only viewer: load `*_history.json`, `*_summary.json` and `*.vti` written by a study (ICD-002) into the approved interface. May run in parallel with any block. |
| 5b | Extend the study file to diffusion, flow and coupled studies and add the manifest to the example scripts (carried over from block 1); edit and validate a study file in the interface. |
| 5c | Run and monitor: a local service that starts a study in a separate process and streams its history. |

The prototype is one self-contained page. Its visual direction is approved: a CAE workbench, a
viewport drawn on the GPU in 2D and 3D with technical-drawing annotations, a model tree, a
property grid with units, mathematical symbols typeset as mathematics. On 2026-12-23 the
owner asked for a lightly changed, more refined version with a glass look; it keeps all of the
above, is in `ui/studio-v3/`, and was approved the same day. Stage 5a is built on it.

### Block 6: Autonomous research

**Objective.** Use external discovery frameworks (an evolutionary code search such as OpenEvolve,
an agentic research harness such as AI Scientist v3) as tools under supervision, first on
differentiable connectivity penalties.

**Entry.** Blocks 1 to 3 closed; a machine with container isolation is available; the owner has
authorised the campaign and its budget.

**Conditions, agreed with the owner.**

- `research/` is a sandbox. Nothing leaves it for the engine without a decision record.
- The scientific question, the metric, the reserved test geometries and the acceptance statistic
  are written down before a campaign starts.
- The evaluator and the reserved data cannot be modified by the code being evolved. Candidate
  code runs without credentials and without network.
- A campaign has a ceiling of model calls and of compute time. No paid service is used without
  authorisation.
- A result is called a candidate until a literature check and an independent validation; a
  positive assessment by a language model is not evidence.
- Start with one framework on one small deterministic CPU benchmark.

### Block 7: Wider physics

**Objective.** Bring into Tecton the phenomena that were outside its scope (ConOps, NGO-6).

**What all of them share.** The mathematical baseline (`docs/SPEC_MATH.tex`) covers steady problems
written as one residual per module. It is not edited: the equations of each new phenomenon are
stated in its decision record, and `docs/ERRATA.md` points to them. Every item closes with the
same evidence as the present modules: a reference solution, conservation checks, and the adjoint
gradient against finite differences on at least 10 cells.

The order below is the implementer's proposal, by dependency: each stage uses what the earlier
ones built. The owner confirmed it on 2026-12-23. Each stage still brings its own decision record.

| Stage | Phenomenon | What it needs that does not exist | Depends on | Reference to verify against |
| :--- | :--- | :--- | :--- | :--- |
| 7a | Vibration: natural frequencies and harmonic response (DR-0007, approved; changes 0015 to 0019) | Mass operator; eigenvalue solver and its derivative, or an indefinite solve per frequency | | Frequencies of a bar and of a beam |
| 7b | Time: transient heat, then transient flow | A time-stepping contract, and an adjoint that runs backwards over the steps | | Decay of a heat mode; decaying Taylor-Green vortex |
| 7c | Large deformation (hyperelastic solids) | Nonlinear strain; load steps; treatment of void cells that turn inside out | change 0011 | Large deflection of a cantilever |
| 7d | Magnetic induction | A module for the induced field, coupled both ways to the flow | TEC-FLW-003 | Hartmann flow with the induced field |
| 7e | Two-way fluid and structure | A way to return the deformed structure to the fixed grid | 7c, TEC-FLW-003 | Published elastic obstacle in a channel |
| 7f | Plasticity, then contact | State that remembers the load path; laws that are not smooth | 7b, 7c | Plastic bar and thick tube; Hertz contact |
| 7g | Turbulence (averaged equations) | A turbulence model with its wall distance; Navier-Stokes that converges on fine grids | TEC-VAL-004 | Turbulent channel, published profiles |
| 7h | Compressible flow, then free surface | New discretisations; density as an unknown; an interface that moves on its own | 7b | Shock tube; dam break |

**Two facts to weigh.**

- *Memory.* Today the gradient costs the same memory however many solver iterations are made
  (CLAUDE.md, section 3.2). With time steps it cannot: the backward pass needs the states of the
  forward one. Either they are all stored, or some are stored and the rest computed again. That is
  the first decision of stage 7b. A third way, suggested by the owner on 2026-12-23, is to keep them
  compressed in a reduced basis (SVD/POD).
- *Size.* Stages 7g and 7h are each comparable to the whole flow module that exists today. They
  come last for that reason and because they need the others.

**Entry.** Block 2 closed. Stages 7a and 7b touch no code of block 3 and may run in parallel with it.

**Decisions needed.** Every stage is class M2; the candidates are listed in
[`decisions/README.md`](decisions/README.md).

**Exit.** Per stage: its requirements hold in the verification matrix, and one example study is
accepted.
