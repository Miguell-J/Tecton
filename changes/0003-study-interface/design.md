# 0003: Design

## Slice A: `tecton.study` (done)

`examples/common.py` held two different things: the set-up of a script's environment (float64,
import path, console encoding) and the assembly of a study (`make_problem`, `init_model`,
`density`, the acceptance metrics, the result figure, checkpoint persistence). The second part
moves, unedited, to `src/tecton/study.py`. `examples/common.py` keeps the first part and
re-exports the names, so no example and no test changes. The library does not switch JAX to
float64 on import; the caller does, as before.

## Slice B: reproduction manifest (proposed)

A function `tecton.manifest.collect(seed, command)` returns the code version, the git commit when
available, the Python version, the platform and the versions of JAX, jaxlib, Equinox, Optax,
NumPy and SciPy. It is written under the key `manifest` of every `*_summary.json`, together with
a format version. ICD-002 is updated and its known gaps 1 and 4 close.

## Slice C: study file and command line (proposed, for gate G2)

The study file is YAML. It is the object the command line runs and the user interface edits, and
it becomes ICD-003. A sketch, for the MBB study:

```yaml
tecton: 1                      # version of this format
name: mbb-beam
domain:
  size: [3.0, 1.0]             # metres
  cells: [120, 40]
physics:
  elasticity:
    model: plane_stress
    material: {youngs: 68.9e9, poisson: 0.33, law: simp, exponent: [1.0, 3.0], floor: 1.0e-4}
    supports:
      - {on: {x: 0.0}, fix: [x]}                # symmetry
      - {on: {point: [3.0, 0.0]}, fix: [y]}     # roller
    loads:
      - {on: {point: [0.0, 1.0]}, force: [0.0, -1000.0]}   # newtons per metre of thickness
objective: {minimise: compliance}
constraints:
  - {volume_fraction: {max: 0.5}}
optimisation:
  outer: 40
  inner: 50
  learning_rate: 2.0e-3
  interface_width: {start: 3.0, end: 1.0, decay: 0.85}     # in cell sizes
seed: 0
```

Units follow DR-0003, alternative B: values are SI, Tecton derives the reference scales from the
study (domain size, solid stiffness, largest load), solves the dimensionless problem, and writes
the scales and the results in SI into the result files.

`tecton run study.yaml --out DIR` validates the file, prints the memory estimate when one is
available, runs the study and writes the artefacts of ICD-002. `tecton check study.yaml` only
validates.

**Implementation note, after G2.** The region key is `at`, not `on` as in the sketch above. YAML
reads `on` as the boolean true, so a key spelled `on` never reaches the reader as text. The
reader now rejects any key that is not text and says why. The meaning approved at G2 (regions
named by coordinates) is unchanged.

### Points for the owner at G2

1. **How a region is named.** The sketch uses `on: {x: 0.0}` for a face and `on: {point: [...]}`
   for a point. Boxes and spheres would follow the same pattern. The alternative is to name
   faces (`left`, `bottom`), which is shorter and less general.
2. **What a study file cannot say.** A coupling map between two physics, or a custom objective,
   is a Python function today. The proposal is that the study file covers the three physics
   modules with their built-in objectives and constraints, and anything beyond stays a Python
   script using `tecton.study`. The file format then grows by need, each addition a change.
3. **The examples.** The proposal is to keep the six example scripts as they are, as the baseline
   evidence, and to add one study file per accepted validation case next to them, with a test
   that the file and the script give the same result.

### Verification planned for slice C

- A schema check rejects an unknown key, a missing required key and a wrong type, each with a
  message that names the key.
- The MBB study file reproduces the summary of `examples/ex02_mbb_beam_2d.py` at the miniature
  preset.
- The same study written with the lengths in metres and scaled by a thousand gives the same
  design (DR-0003, section 8).
