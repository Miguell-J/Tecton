# Studies under a harmonic force

`examples/ex06_vibration.py`, full preset, 96 x 48 cells, 40 x 40 iterations. Workflow `Validation`, runs
51372625830 (`ex06-response`) and 51372606404 (`ex06-material`), processor of the CI service. Unit force on
the fixed mass. All quantities are dimensionless (DR-0003).

## Least amplitude at frequency 0.08, material up to 40 %


| Seed | Verdict | Amplitude, initial design | Final | Material | First frequency | Margin to it | Leftover | Pieces | Time (min) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | accepted | 347.0 | 115.81 | 40.0 % | 0.1475 | 0.71 | 10 % | 1 | 5 |
| 1 | accepted | 1285.6 | 113.31 | 40.0 % | 0.1485 | 0.71 | 9 % | 1 | 3 |
| 2 | accepted | 233.6 | 115.59 | 40.0 % | 0.1474 | 0.71 | 10 % | 1 | 4 |

## Least material, amplitude up to 150 at frequencies 0.05 and 0.08

| Seed | Verdict | Amplitude, initial design | Final | Material | First frequency | Margin to it | Leftover | Pieces | Time (min) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | accepted | 29547.5, 347.0 | 114.79, 151.50 | 36.7 % | 0.1351 | 0.65 | 15 % | 1 | 6 |
| 1 | accepted | 268.1, 1285.6 | 113.16, 149.05 | 37.4 % | 0.1356 | 0.65 | 16 % | 1 | 7 |
| 2 | accepted | 867.5, 233.6 | 113.56, 149.58 | 37.0 % | 0.1356 | 0.65 | 15 % | 1 | 6 |

![Least amplitude, seed 0](response-seed0-result.png)

![Least material, seed 0](material-seed0-result.png)

## Reading

- The amplitudes of the initial designs say little: at the final width and power some of them have their first
  resonance next to the force (seed 0, frequency 0.05: 29 547). The ratio to them is not a measure of gain.
- The three seeds end within 2.3 % of one another in amplitude, and within 0.7 points in material.
- In the second study the limit at 0.08 decides and the one at 0.05 is slack. Seed 0 ends 1.0 % above the limit,
  at the edge of the criterion.
- An earlier run of the first study, 51369474110, on other machines of the same service, gave 117.1, 113.6 and
  115.4. A study is not repeated to the last digit from one machine to another.
- At the quick preset (48 x 24 cells) seed 2 of the second study was rejected: it needed all the material
  allowed (40.02 %) to hold the limit. The limit was not changed.
- No study was made in 3D, nor with a force above the first resonance.
