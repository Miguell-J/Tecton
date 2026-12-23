# ICD-003: Study file and command line

Outline after NASA/SP-2016-6105, Appendix L, tailored. It defines the declarative study file
read by `tecton run`, by `tecton check` and, later, by the user interface. Realised by
`src/tecton/studyfile.py` and `src/tecton/cli.py`.

## 1.0 Introduction

### 1.1 Purpose and scope

Format version 1 covers a linear elasticity study with compliance as the objective, in two or
three dimensions. A study the format cannot express stays a Python script on `tecton.study`.
The format grows by need, each addition through a change.

### 1.2 Precedence

Decision record DR-0003 (units) takes precedence over this document.

### 1.3 Responsibility and change authority

Adding an optional key is class M0. Changing the meaning of an existing key, or of a default,
changes what existing files compute and needs a new format version. One exception has been made:
decision DR-0004 (class M1, 2026-12-09) changed the default preconditioner from `diagonal` to
`auto` within format version 1. It moves each solve within its tolerance, not the meaning of a result (a complete study can end
on a visibly different design; see `changes/0007-multigrid-default/findings.md`); a file
that needs the earlier arithmetic states `preconditioner: diagonal`. A result is tied to the code
version by its manifest.

## 2.0 Documents

Applicable: `se/decisions/math/H-units/H1-reference-scales/DR-0003-units.tex`.
Reference: `examples/studies/mbb-beam.yaml`, [ICD-002](ICD-002-run-artifacts.md).

## 3.0 Interfaces

### 3.1 General

#### 3.1.3 Coordinate systems

The domain is the box from the origin to `domain.size`. Axes are `x`, `y` and, in three
dimensions, `z`.

#### 3.1.4 Engineering units, tolerances and conversion

Every value is SI: metres, pascals, newtons. No other unit is accepted. In two dimensions a force is per
metre of thickness: divide the total load of a plate by its thickness before writing it (DR-0003,
section 9.3).

By DR-0003, alternative B, the reference scales are taken from the study and cannot be
overridden: the length is the shortest side of the domain, the stiffness is the Young's modulus
of the solid, the force is the largest load. The solver receives the dimensionless problem. The
derived scales are, in `d` dimensions, displacement `F / (E L^(d-2))`, compliance force times
displacement, and stress `F / L^(d-1)`. Results are written in SI together with the scales and
the dimensionless values.

The regularisation weights are dimensionless and act on the dimensionless problem.

### 3.2 Interface requirements

#### 3.2.6 Software and data

The file is YAML. An unknown key, a missing required key or a value of the wrong type is an
error whose message names the key by its path, for example `domain.cells`.

| Key | Required | Meaning | Default |
| :--- | :--- | :--- | :--- |
| `tecton` | yes | Format version, `1` | |
| `name` | yes | Name of the study; prefix of the result files | |
| `domain.size` | yes | Two or three lengths | |
| `domain.cells` | yes | Cells per axis | |
| `physics.elasticity.model` | no | `plane_stress` or `plane_strain`, in two dimensions | `plane_stress` |
| `physics.elasticity.material.youngs` | yes | Young's modulus of the solid | |
| `physics.elasticity.material.poisson` | yes | Poisson's ratio | |
| `physics.elasticity.material.law` | no | Interpolation law; `simp` | `simp` |
| `physics.elasticity.material.exponent` | no | Start and end of the exponent continuation | `[1.0, 3.0]` |
| `physics.elasticity.material.exponent_step` | no | Increase of the exponent per outer iteration | `0.25` |
| `physics.elasticity.material.floor` | no | Stiffness of the void relative to the solid | `1.0e-4` |
| `physics.elasticity.solver.preconditioner` | no | `auto` (multigrid when the grid and the supports allow, else diagonal), `diagonal`, or `multigrid` (an error if it does not apply). The summary records which one ran. | `auto` |
| `physics.elasticity.supports[]` | yes | `at` and `fix`, see below | |
| `physics.elasticity.loads[]` | yes | `at: {point: [...]}` and `force: [...]` | |
| `objective.minimise` | yes | `compliance` | |
| `constraints[]` | yes | `volume_fraction: {max: v}` is required; `connected: persistence` or `connected: spectral` with `lambda2_min` is optional | |
| `optimisation.outer`, `.inner` | yes | Outer iterations and steps per outer iteration | |
| `optimisation.learning_rate` | no | | `2.0e-3` |
| `optimisation.interface_width` | no | `start`, `end` in cell sizes, and `decay` per outer iteration | `3.0`, `1.0`, `0.85` |
| `optimisation.regularisation` | no | `eikonal`, `perimeter`, `curvature` | `0.1`, `1.0e-3`, `0.0` |
| `optimisation.network` | no | `width`, `frequencies`, `frequency_scale`, `fit_steps` | `64`, `48`, `2.0`, `800` |
| `optimisation.initial` | no | `holes` per axis and `radius` of the perforated initial design | two per shortest side, `0.35` |
| `seed` | no | Random seed | `0` |

Keys are text. YAML reads `on`, `off`, `yes` and `no` as booleans, so they are not used as keys;
a file that uses one is rejected with that explanation.

A region is named by coordinates. `at: {x: 0.0}` selects the nodes of the plane `x = 0`;
`at: {point: [3.0, 0.0]}` selects the node nearest to the point. `fix` lists the displacement
components set to zero.

Command line:

| Command | Behaviour | Exit status |
| :--- | :--- | :--- |
| `tecton check FILE [--estimate]` | Validates the file and prints the study and its reference scales; with `--estimate`, also the memory estimate. | 0 valid, 2 invalid |
| `tecton run FILE [--out DIR] [--quiet] [--no-estimate] [--force]` | Validates, prints the memory estimate of one physics evaluation with its gradient, runs, writes the results to `DIR` (default `outputs/<name>`). Does not start when the estimate exceeds the memory limit the device reports, unless `--force`. | 0 accepted, 1 not accepted, 2 invalid file, 3 not started (memory) |

Result files: `<name>_summary.json`, `<name>_history.json` and, in two dimensions,
`<name>_result.png`. The summary holds `format`, `accepted`, `acceptance`, `reference_scales`,
`results` (SI), `dimensionless`, and `manifest` (code version, commit, dependency versions,
platform, seed, command, time).

## Known limits of format version 1

1. Elasticity only. Diffusion, flow and coupled studies are not yet expressible.
2. Point loads and supports on planes or points only; no distributed load, no fixed solid or
   void region.
3. The acceptance criteria are fixed: volume violation below 1%, checkerboard index below 0.05,
   one solid component, compliance reduced.
