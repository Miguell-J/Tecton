# 0020: Measurement for the damping decision

| | |
| :--- | :--- |
| Class | M0 (neutral): a tool outside the engine and a decision record |
| Status | accepted 2026-12-23 |
| Opened | 2026-12-23 |
| Requested by | Project owner, 2026-12-23: damping, among the three next steps offered at the end of stage 7a |
| Prepares | [DR-0009](../../se/decisions/math/B-physics/B4-time-frequency/DR-0009-damping.tex) |

## What

- `tools/damping_prototype.py`, NumPy and SciPy only: where damping changes the response; viscous damping
  against a constant loss factor; energy lost in leftover material; cost of a damped solve with four
  methods; the reduced response with its bound; the gradient at a resonance.
- Decision record DR-0009, proposed, with three independent choices.

## Why

Damping changes the problem that is solved (class M2), and the choice is the owner's. Stage 7a left the
harmonic response without a meaning near a resonance.

## What the measurement changed

The design of change 0017 left the solver of a damped problem open. The MINRES used there does serve it,
at five to eight times the iterations of the best method, so the record asks for the solver too.

## What it does not do

The engine does not know damping. Nothing in `src/` changes.
