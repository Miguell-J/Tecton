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

As of 2026-12-14.

| Item | State |
| :--- | :--- |
| Baseline | `v0.3.0-multigrid-baseline` (after the M1 change 0007); outcomes in `se/baseline/`. The first baseline was `v0.1.0-baseline` |
| Gate G1, requirements | passed 2026-12-08 ([`reviews/G1-requirements.md`](reviews/G1-requirements.md)) |
| Requirements | 44; see the verification matrix of the latest CI run |
| Validation cases | 7; 3 accepted, 2 rejected, 2 never run ([`requirements/validation.yaml`](requirements/validation.yaml)) |
| Changes accepted | 0001 to 0008: package, releases `v0.2.0` and `v0.3.0`, study file and command line, multigrid measurement, option and default (M1), memory estimate |
| Release | `v0.3.0` (block 1 closed) |
| Block in progress | **Block 2, solvers** |
| Decisions taken | DR-0001 engineering organisation; DR-0002 keep the cold start; DR-0003 units by alternative B; DR-0004 multigrid by alternative B |
| Gates passed | G1 requirements; G2 design of change 0003; G3 block 1; G4 releases `v0.2.0` and `v0.3.0` |
| Decisions waiting for the owner | none. Two questions noted in DR-0004, section 7: rewording TEC-ADJ-004, and confirming the default after timing on a GPU |
| User interface | Prototype approved by the owner, simulated data: [`../ui/prototype/index.html`](../ui/prototype/index.html) |

## Next actions

In order. Each is one change unless stated.

1. **Close change 0009** (manifest in the example scripts): read the CI run of the latest commit
   on `main`; if green, tick its tasks and set it to accepted. Its CI runs were cancelled twice by
   later pushes and its result was never read.
2. **Write the two decision records of block 2**, in `se/decisions/math/C-solvers/C4-tolerances/`.
   The measurement is done (`tools/measure_tolerance.py`, workflow `Measurements`, runs
   49350796552 and 49350805197 on 2026-12-14); the tables are in the `evidence/` folder there.
   What they show, for the MBB study at 120 x 40 with the default (multigrid) preconditioner:
   - **Tolerance (candidate DR-C04).** Iterations per solve: 26 at 1e-4, 36 at 1e-6, 44 at 1e-8,
     53 at 1e-10 (today). The relative error of the adjoint gradient is about a tenth of the
     tolerance (1.3e-7 at 1e-6, 1.6e-5 at 1e-4); the objective is accurate to 1e-9 or better at
     every tolerance. Loosening to 1e-6 would save a third of the iterations. Diffusion: 13, 19,
     22, 26 iterations, same picture. The question for the owner is how much gradient error the
     optimisation tolerates, and whether a third of the solver work is worth a second arithmetic;
     the gain is modest now that multigrid has cut the iterations.
   - **Failure (candidate DR-C03).** The residual at which rounding stops the solver (the floor)
     is at worst 1.9e-12 with multigrid and 1.5e-11 with the diagonal preconditioner, against a
     tolerance of 1e-10: a margin of 51 with multigrid and of 7 with the diagonal one. The
     failures recorded in `docs/RESIDUO_CG.md` happened with the diagonal preconditioner. In no
     study run since has a solve failed. A finding to put in the record: when asked for 1e-12
     the forward solve was reported as converged on all 41 designs, yet the gradient was not
     finite on 15 of them. The forward and the adjoint solve do not fail together.
   Compare on one machine (risk R-12). Do not implement before the owner decides.
3. Work that needs no decision and may run in any order: the study file for diffusion studies
   (block 5b); the read-only viewer (block 5a); vectorised persistence pairing, if results stay
   identical, and the benchmark suite (block 3).
4. **Block 2 closes** when the owner has run the Colab notebook below and its results are read:
   then write the gate review of the block. The implementer does not wait for it.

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
