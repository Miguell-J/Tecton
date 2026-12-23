# 0018: Reduced response for curves over many frequencies

| | |
| :--- | :--- |
| Class | **M2 (formulation)**: an approximation with a known error, used for curves only |
| Status | accepted 2026-12-23 |
| Opened | 2026-12-23 |
| Decision | [DR-0007](../../se/decisions/math/B-physics/B4-time-frequency/DR-0007-vibration.tex), alternatives L and J, condition 7 |
| Requirements | TEC-VIB-013 and TEC-VIB-014 (new) |

## What

Stage 9 of the validation programme set by the owner. `reduce_response` projects the harmonic problem on
the known modes and the static state, and gives a curve over any number of frequencies. For each one it
reports the residual in the full equations, a bound on the error, and whether the frequency lies in the
range where the approximation can be trusted.

## What it does not do

- It has no gradient; asking for one raises an error. Gradients use the full response (alternative J).
- It says nothing about speed. The reduced system is small, but it needs the modes and two static solves
  first; times are measured in change 0019.
