# Studies that raise the natural frequency

`examples/ex06_vibration.py`, full preset, 40 x 40 iterations, material up to 40 %, fixed mass of half the
material allowed. Workflow `Validation`, run 51369474110, commit 8c32205, processor of the CI service. All
quantities are dimensionless (DR-0003).

## 2D, 96 x 48 cells


| Seed | Verdict | Aggregate frequency, initial design | Final | Lowest two, final | Lowest two of the part | Outer iterations with a false mode | Changes in the number of modes | Ratio to the cleared design | Leftover | Pieces | Time (min) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| 0 | accepted | 0.0505 | 0.1446 | 0.1446, 0.2932 | 0.1567, 0.3563 | 0 | 0 | 0.998 | 14 % | 1 | 4 |
| 1 | accepted | 0.0861 | 0.1459 | 0.1459, 0.2788 | 0.1567, 0.3416 | 0 | 0 | 0.998 | 13 % | 1 | 5 |
| 2 | accepted | 0.0314 | 0.1455 | 0.1455, 0.2829 | 0.1566, 0.3496 | 0 | 0 | 0.997 | 13 % | 1 | 7 |

## 3D, 32 x 16 x 16 cells


| Seed | Verdict | Aggregate frequency, initial design | Final | Lowest two, final | Lowest two of the part | Outer iterations with a false mode | Changes in the number of modes | Ratio to the cleared design | Leftover | Pieces | Time (min) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| 0 | accepted | 0.1076 | 0.1310 | 0.1367, 0.1369 | 0.1615, 0.1617 | 0 | 0 | 0.994 | 28 % | 1; mesh closed, 1 | 32 |
| 1 | accepted | 0.1075 | 0.1321 | 0.1379, 0.1380 | 0.1616, 0.1616 | 0 | 0 | 0.994 | 26 % | 1; mesh closed, 1 | 31 |
| 2 | accepted | 0.1074 | 0.1318 | 0.1376, 0.1377 | 0.1614, 0.1616 | 0 | 0 | 0.994 | 26 % | 1; mesh closed, 1 | 23 |

"Leftover": cells with density between 0.03 and 0.3. "Part": the final design made solid above density 0.5 and
empty below.

![2D, seed 0](2d-seed0-result.png)

![2D, seed 0: modes](2d-seed0-modes.png)

![2D, seed 0: frequencies along the study](2d-seed0-dynamics.png)

![3D, seed 0](3d-seed0-result.png)

![3D, seed 0: modes](3d-seed0-modes.png)

The first mode, animated: [`2d-seed0-mode1.gif`](2d-seed0-mode1.gif). The amplitude is chosen for the drawing.

## Reading

- **False modes.** None at any of the 40 outer iterations of any seed. Emptying everything below density 0.5
  moves the frequency by 0.2 to 0.6 %, so the leftover, 13 to 28 % of the cells, is the diffuse interface and
  not a structure of its own. Alternative E was enough in this problem; it says nothing about others.
- **Equal frequencies.** In 3D the two lowest frequencies are bending in the two transverse directions and
  end 0.1 % apart. The study goes through them without a jump.
- **Model against part.** The part is 7 to 8 % above the model in 2D and 17 to 18 % in 3D, where the interface
  takes a larger share of 16 cells. The model is on the low side in every case.
- **Not the best frequency found.** In 2D the study of change 0017 that lowers an amplitude ends with a first
  frequency of 0.1474 to 0.1485 in the model, above the 0.1446 to 0.1459 reached here. As parts the order is the
  opposite: 0.154 to 0.155 against 0.157. The difference is smaller than the error of the interface, and these studies do
  not show which design is better.
- An earlier 3D run of the three seeds, 51362675775, gave 0.1310, 0.1320 and 0.1322.
- At the quick preset in 3D (16 x 8 x 8 cells) seed 0 was rejected: 15 pieces.
- One resolution per dimension. No mesh convergence study was made.
