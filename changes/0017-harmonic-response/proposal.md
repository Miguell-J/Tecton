# 0017: Harmonic response and its gradient

| | |
| :--- | :--- |
| Class | **M2 (formulation)**: a new problem is solved. No existing number changes |
| Status | accepted 2026-12-23 |
| Opened | 2026-12-23, after three accepted studies of change 0016 |
| Decision | [DR-0007](../../se/decisions/math/B-physics/B4-time-frequency/DR-0007-vibration.tex), alternatives C and J, condition 6 |
| Requirements | TEC-VIB-010 to TEC-VIB-012 (new) |

## What

Stage 8 of the validation programme set by the owner. `HarmonicResponse` gives the amplitude of an
undamped structure under a force that oscillates at a given frequency, with the adjoint gradient in the
density, in the frequency and in the force. It measures the distance to the nearest known resonance and
says when a frequency is too close to one, or beyond the modes that were computed.

Two studies use it, under a unit force on the fixed mass of change 0016: the least amplitude at one
frequency, and the least material with the amplitude limited at two frequencies.

## What it does not do

- No damping: at a resonance the amplitude has no limit.
- A study checks the distance to a resonance at the end, not at every step.
- The study file and the command line do not know it; the studies are in `examples/ex06_vibration.py`.
