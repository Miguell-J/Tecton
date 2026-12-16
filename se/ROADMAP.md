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

As of 2026-12-16.

| Item | State |
| :--- | :--- |
| Baseline | `v0.3.0-multigrid-baseline` (after the M1 change 0007); outcomes in `se/baseline/`. The first baseline was `v0.1.0-baseline` |
| Gate G1, requirements | passed 2026-12-08 ([`reviews/G1-requirements.md`](reviews/G1-requirements.md)) |
| Requirements | 48; see the verification matrix of the latest CI run |
| Validation cases | 7; 3 accepted, 2 rejected, 2 never run ([`requirements/validation.yaml`](requirements/validation.yaml)) |
| Changes accepted | 0001 to 0009: package, releases `v0.2.0` and `v0.3.0`, study file and command line, multigrid measurement, option and default (M1), memory estimate, manifest in the examples |
| Release | `v0.3.0` (block 1 closed) |
| Block in progress | **Block 2, solvers** |
| Decisions taken | DR-0001 engineering organisation; DR-0002 keep the cold start; DR-0003 units by alternative B; DR-0004 multigrid by alternative B |
| Gates passed | G1 requirements; G2 design of change 0003; G3 block 1; G4 releases `v0.2.0` and `v0.3.0` |
| Decisions waiting for the owner | DR-0005 (failure policy) and DR-0006 (solver tolerance), both proposed on 2026-12-16. Also noted in DR-0004, section 7: rewording TEC-ADJ-004, and confirming the multigrid default after timing on a GPU |
| User interface | Prototype approved by the owner, simulated data: [`../ui/prototype/index.html`](../ui/prototype/index.html) |

## Next actions

In order. Each is one change unless stated.

1. **Close change 0010** (flow with coupled forces). State when work stopped on 2026-12-16:
   - Its tests are on `main`. The CI run of the latest commit was not read; read it first. Two
     tests were corrected after the first runs (see the proposal); if they still fail, examine.
   - **Finding, cause not yet confirmed.** Flow and heat coupled both ways do not converge when
     the convective term is on. `changes/0010-flow-coupled-forces/evidence/natural-convection-first-run.md`
     shows: Navier-Stokes alone converges; coupled, it fails on the second sweep even with zero
     buoyancy; Stokes converges in every setting. The likely cause is the stopping rule of the
     Newton iteration, which is relative to the residual of the starting point: on the second
     sweep the flow solve starts from a state that has already converged, so the target is below
     what rounding allows. DR-0002, section 4.2, described this trap. The direct check (the flow
     solved again from its own solution) was added to `tools/diagnose_natural_convection.py` and
     started as workflow run 49863920117, which was not read. Read it:
     `gh run download 49863920117 -n natural-convection`.
   - If the check confirms it, the remedy is a stopping rule tied to a fixed reference. That is a
     tolerance policy, class M2: add it to DR-0005 (still proposed) as a second inconsistency and
     let the owner decide. Do not change the rule before that.
2. **Owner decisions on DR-0005 and DR-0006** (`se/decisions/math/C-solvers/C4-tolerances/`).
   Both are written and measured. DR-0005: judge the adjoint solve by the acceptance rule of the
   forward solve. DR-0006: relative tolerance 1e-8 in place of 1e-10. Each is class M2; implement
   only what the owner chooses, as one change per record, with the verification its section 8
   lists.
3. Work that needs no decision and may run in any order:
   - the study file for diffusion, flow and coupled studies (block 5b), so that a thermal,
     electrically driven or natural-convection study can be stated in YAML; today these need a
     Python script on `tecton.study` and `tecton.physics.modules.transfers`;
   - an example study for each coupling verified in change 0010 (an electromagnetic pump; a
     natural-convection cell once item 1 is resolved), at a size that runs on the Colab queue;
   - the read-only viewer (block 5a); vectorised persistence pairing, if results stay identical,
     and the benchmark suite (block 3).
   - `tools/render_design.py` and the workflow `Gallery` render the exported mesh of the 3D
     example to images; the workflow has not been run.
4. **Block 2 closes** when the records are decided and implemented and the owner has run the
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

Separately, on any machine with LaTeX: build the PDFs of the decision records
(`latexmk -pdf` with `TEXINPUTS` pointing at `se/decisions/math//`, or the workflow
`Decision records`). DR-0004 has never been built since it was written.

The runner was checked without a GPU only as far as the commands it builds; it has not been run
since it was extended on 2026-12-14.

Done since 2026-12-08: block 1 closed and released as `v0.3.0`; in block 2, the multigrid
preconditioner measured (0005), written (0006) and made the default (0007, M1), and the memory
estimate before a study (0008).

## Blocks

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
| Geometric multigrid preconditioner for elasticity and diffusion | M1 | DR-0004, proposed; measured: 1 327 iterations to about 50, flat under refinement |
| Graded policy when a solve misses its tolerance | M2 | candidate DR-C03 |
| Looser tolerance early in the optimisation | M2 | candidate DR-C04 |
| Memory and time estimate before a study starts | M0 | none |

**Entry.** Block 1 closed. The warm-start measurement may be made earlier; it changes no result.

**Exit.** (The GPU items are run by the owner; see "To be run by the owner".) The technical performance measure "Krylov iterations per solve at fixed resolution"
(SEMP 7.4) is recorded before and after; a 3D study at 48 cubed completes on the target GPU; a
new baseline is tagged, because M1 changes move the last digits; TEC-VAL-004 and TEC-VAL-007 have
a recorded result.

**Known trap, already analysed.** The Krylov stopping rule is relative to the residual of the
starting point. With a warm start it silently tightens the tolerance and can fall below the
rounding floor. See DR-0002, section 4.2. The coupled fixed-point solver already passes the
previous state and is therefore already subject to this.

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
| 5a | Read-only viewer: load `*_history.json`, `*_summary.json` and `*.vti` written by a study (ICD-002) into the prototype. May run in parallel with any block. |
| 5b | Extend the study file to diffusion, flow and coupled studies and add the manifest to the example scripts (carried over from block 1); edit and validate a study file in the interface. |
| 5c | Run and monitor: a local service that starts a study in a separate process and streams its history. |

The prototype is one self-contained page. Its visual direction is approved: a CAE workbench, a
viewport drawn on the GPU in 2D and 3D with technical-drawing annotations, a model tree, a
property grid with units, mathematical symbols typeset as mathematics. Keep it; do not restyle.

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
