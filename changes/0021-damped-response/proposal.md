# 0021: Harmonic response with damping

| | |
| :--- | :--- |
| Class | **M2 (formulation)**: a new problem is solved. No existing number changes |
| Status | in progress: implemented and tested; the two studies were not evaluated yet |
| Opened | 2026-12-23, on the decision of the owner |
| Decision | [DR-0009](../../se/decisions/math/B-physics/B4-time-frequency/DR-0009-damping.tex), alternatives A, H and J |
| Requirements | TEC-ADJ-011, TEC-VIB-015 to TEC-VIB-019 (new); TEC-VIB-012 and TEC-VIB-014 (text changed by alternative J) |

## What

- `DampedResponse`: the amplitude and the delay of a structure under a force that oscillates, with damping
  proportional to mass and stiffness, and the gradient in the density, the frequency, the force and
  the two damping constants.
- COCR, a Krylov method for complex symmetric systems, among the methods of the core.
- The reduced response of change 0018 with damping, with its bound.
- How much a result rests on the damping value, for the full and for the reduced response.
- `examples/ex06_vibration.py --damping`: a force band that contains resonances.

## Requirements whose text changes

| Requirement | Before | After |
| :--- | :--- | :--- |
| TEC-VIB-012 | No frequency within 0.02 of a known resonance is marked as safe | The same without damping. With damping such a frequency is accepted when the modes converged and no resonance below it is unknown |
| TEC-VIB-014 | A reduced response is not trusted near a resonance | The same without damping. With damping it follows TEC-VIB-012 |

The first change was put to the owner in DR-0009. The second follows from it and is recorded in section 7 of
the record.

## What it does not do

- No constant loss factor (alternative B), no ratio per mode, no damper or damping law per material.
- No default ratio. A study without a stated value is undamped and gives the numbers it gave.
- No largest value over a band: the objective is the mean of the squared amplitude at chosen frequencies.
- The study file and the command line do not know vibration, damped or not.
