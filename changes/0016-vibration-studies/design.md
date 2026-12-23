# 0016: Design

## The problem

Box `[0,2] x [0,1]` (2D) or `[0,2] x [0,1]^2` (3D), clamped at `x = 0`. A mass of half the material allowed
sits on the middle quarter of the opposite face; the cells behind it are always solid, so that it is
attached to something. Material limit 40 %.

Minimise `mu_agg / mu_agg(start)` plus the geometric terms of the other studies, with the volume
constraint in the Augmented Lagrangian. Continuation of the interface width and of the SIMP power as in
`ex02`.

## Acceptance

| Criterion | Source |
| :--- | :--- |
| Volume violation below 1 %; checkerboard index below 0.05; one solid component | the criteria of `ex02` |
| Aggregate frequency above that of the initial design at the same interface width and power | as `ex02` does with compliance |
| Modal result valid: converged, last group complete, no false mode among those used, and the frequency survives when everything below density 0.5 is emptied | TEC-VIB-008 |

## What is recorded and does not decide

- *Spectrum of the part*: the final design made solid above density 0.5 and empty below. It shows how far
  the model, with its diffuse interface, is from the part.
- *Leftover*: fraction of cells with density between 0.03 and 0.3, the range in which false modes live.
- *Along the study*: false modes and number of modes at every outer iteration.

## Reading the figures

Three kinds of quantity appear and are labelled as such: frequencies, which are results, dimensionless
by DR-0003; the frequencies of the model against those of the part, which show the approximation; and
the shapes, whose amplitude is chosen for the drawing.

## Where it runs

Workflow `Validation`, option `ex06`: 2D and 3D, seeds 0, 1 and 2.
