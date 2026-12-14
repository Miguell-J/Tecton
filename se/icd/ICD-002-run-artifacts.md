# ICD-002: Run artefacts

Outline after NASA/SP-2016-6105, Appendix L, tailored. It describes the files a study writes,
as implemented at `v0.1.0-baseline`. A user interface or any other tool reads a study through
these files.

## 1.0 Introduction

### 1.1 Purpose and scope

Files written by the example studies and by the training loop: results, history, checkpoints
and exported geometry.

### 1.2 Precedence

The code in `src/tecton/optim/trainer.py` and `examples/` is the realisation of this document.

### 1.3 Responsibility and change authority

A change to a file name or to a key is class M0. It needs a version field before it is made
(see section 3.2.6, item 4).

## 2.0 Documents

Reference: `README.md` (section on running the examples), `docs/CONECTIVIDADE_PYVISTA.md`.

## 3.0 Interfaces

### 3.1 General

A study `exNN` writes to `outputs/exNN/` unless `--out` is given.

### 3.2 Interface requirements

#### 3.2.6 Software and data

| File | Format | Content |
| :--- | :--- | :--- |
| `exNN_summary.json` | JSON object | Final metrics, `acceptance` (criterion to boolean) and `accepted`. |
| `exNN_history.json` | JSON object | One list per key, one entry per outer iteration. |
| `exNN_result.png` | PNG | Geometry, physical field, loss curve, constraint curves. |
| `exNN_fields.vti` | VTK image data | Density, `component_id`, and physical fields (with `--pyvista`). |
| `ex05_design.stl`, `.obj` | Mesh | Zero level set, closed and oriented. |
| `ex05_design.vtp` | VTK poly data | Surface with interpolated stress (with `--pyvista`). |
| `<tag>.eqx` | Equinox leaves | Model, optimiser state, multipliers, random key. |
| `<tag>.json` | JSON object | `outer`, `config`, `history` of the checkpoint. |

Keys of the history, each a list indexed by outer iteration:

| Key | Meaning |
| :--- | :--- |
| `outer` | Outer iteration index. |
| `objective` | Objective at the end of the outer iteration. |
| `lagrangian` | Augmented Lagrangian value. |
| `violation` | Maximum constraint violation. |
| `tau`, `lam`, `mu` | Penalty parameter and multipliers after the update. |
| `eps`, `penalty` | Interface width and material exponent used. |
| `equality`, `inequality` | Constraint values. |
| `inner_loss` | Loss at every inner step (a list per outer iteration). |
| `metrics` | Named scalars reported by the study. |
| `elapsed_s` | Wall time since the start, in seconds. |

Every summary, from a study file (ICD-003) or from an example script, carries `format` (1),
`preconditioner` and `manifest`: code version, commit, Python, platform, dependency versions, seed,
command and time (changes 0003 and 0009). Gaps 1 and 4 below are closed for summaries; the history
files and the checkpoints still carry neither.

Known gaps, recorded here so that a reader of these files does not assume otherwise:

1. The summary and history do not record the code version, the dependency versions or the
   command line.
2. The checkpoint JSON repeats the whole history at every save.
3. A checkpoint can only be read by a model of identical structure.
4. No file carries a format version.
