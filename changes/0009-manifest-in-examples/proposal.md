# 0009: Reproduction manifest in the example scripts

| | |
| :--- | :--- |
| Class | M0 (neutral): only the summary file gains keys |
| Status | accepted, 2026-12-16 |
| Opened | 2026-12-14 |
| Requirements | TEC-OPS-002 (new) |

## What

The summary written by each example script (`ex01` to `ex05`) gains `format`, `preconditioner` and
`manifest`: code version, commit, Python and platform, versions of JAX, jaxlib, Equinox, Optax,
NumPy and SciPy, seed, command and time.

## Why

Change 0003 gave the manifest to study-file runs only and left the example scripts unchanged
(ICD-002, known gaps 1 and 4). Change 0007 then showed that two runs of the same study on two
machines end on different designs: a result that does not say where and with what it was produced
cannot be compared with another. The runs the owner will make on Colab are example scripts.

## What does not change

No computed number, and no key that existed. One function, `tecton.study.save_summary`, is called
where `save_json` was called for the summary.
