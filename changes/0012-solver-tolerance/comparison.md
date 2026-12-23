# Example studies before and after changes 0011 and 0012

Before: change 0007 (tolerance 1e-10, window 1e-9). After: workflow `Validation`, run 51353060916 on commit
b57fa63 (tolerance 1e-8, window 1e-7, one acceptance rule for both solves). Verdicts are given as
multigrid / diagonal preconditioner; the objective and the pieces are those of the default, multigrid.

| Study | Verdict before | Verdict after | Objective before | Objective after | Change | Change, diagonal | Pieces before | Pieces after |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ex01 | rejected / rejected | rejected / rejected | 2.167 | 2.169 | +0.1 % | +0.7 % | 24 | 11 |
| ex01-connected | accepted / accepted | accepted / accepted | 2.347 | 2.403 | +2.4 % | +2.7 % | 1 | 1 |
| ex02 | accepted / accepted | accepted / accepted | 215.1 | 216.4 | +0.6 % | -0.2 % | 1 | 1 |
| ex04-fsi | accepted / accepted | accepted / accepted | 0.01069 | 0.01047 | -2.1 % | +1.0 % | 1 | 1 |
| ex04-thermo | rejected / rejected | rejected / rejected | 2.301 | 2.285 | -0.7 % | -0.5 % | 7 | 8 |
| ex05-quick | accepted / accepted | accepted / accepted | 208.5 | 208.5 | +0.0 % | -0.0 % | 1 | 1 |

**Every verdict is the same**, with both preconditioners, and the criterion that fails in the two rejected
studies is the same: number of pieces. The final objective moves by at most 2.7 %, in either
direction. This is the effect already seen in change 0007: a different last digit sends the
optimisation down another path, to a design of comparable quality. Within this run, `ex04-fsi` ends 4 %
apart with the two preconditioners (1 % in change 0007). One run per study cannot tell a drift from this
scatter; several seeds would (block 3, acceptance statistic).

Times are not compared with those of change 0007: the runners are shared machines and differ.

The tables below are written by `tools/compare_validation.py` and compare the two preconditioners.

## Example studies with the multigrid and with the diagonal preconditioner

| Study | Verdict, multigrid | Verdict, diagonal | Criteria that differ | Time, multigrid (s) | Time, diagonal (s) | Faster by |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| ex01 | rejected | rejected | none | 67 | 188 | 2.8x |
| ex01-connected | accepted | accepted | none | 153 | 195 | 1.3x |
| ex02 | accepted | accepted | none | 154 | 401 | 2.6x |
| ex04-fsi | accepted | accepted | none | 1038 | 676 | 0.7x |
| ex04-thermo | rejected | rejected | none | 120 | 395 | 3.3x |
| ex05-quick | accepted | accepted | none | 89 | 99 | 1.1x |

All verdicts and all acceptance criteria equal: **yes**.

### ex01

| Quantity | Multigrid | Diagonal | Relative difference |
| :--- | ---: | ---: | ---: |
| volume_violation | 0 | 0.000932058 | 1.0e+00 |
| final_constraint_violation | 0 | 0.000932034 | 1.0e+00 |
| checkerboard_index | 9.28505e-06 | 0.000231985 | 9.6e-01 |
| solid_components | 11 | 19 | 4.2e-01 |
| t_max_final | 4.41344 | 4.36296 | 1.1e-02 |
| compliance_final | 2.16896 | 2.15019 | 8.7e-03 |
| volume_fraction | 0.298421 | 0.30028 | 6.2e-03 |
| compliance_initial_design | 24.4754 | 24.3981 | 3.2e-03 |
| grayness | 0.292229 | 0.292268 | 1.3e-04 |
| volume_target | 0.3 | 0.3 | 0.0e+00 |
| outer | 40 | 40 | 0.0e+00 |
| inner | 50 | 50 | 0.0e+00 |
| format | 1 | 1 | 0.0e+00 |

### ex01-connected

| Quantity | Multigrid | Diagonal | Relative difference |
| :--- | ---: | ---: | ---: |
| volume_violation | 0 | 0.00513915 | 1.0e+00 |
| final_constraint_violation | 0 | 0.00513913 | 1.0e+00 |
| checkerboard_index | 0.000241121 | 9.56582e-05 | 6.0e-01 |
| t_max_final | 5.39015 | 5.33076 | 1.1e-02 |
| volume_fraction | 0.299543 | 0.301542 | 6.6e-03 |
| grayness | 0.297515 | 0.296504 | 3.4e-03 |
| compliance_final | 2.40339 | 2.39556 | 3.3e-03 |
| compliance_initial_design | 24.4763 | 24.4754 | 3.7e-05 |
| volume_target | 0.3 | 0.3 | 0.0e+00 |
| solid_components | 1 | 1 | 0.0e+00 |
| outer | 40 | 40 | 0.0e+00 |
| inner | 50 | 50 | 0.0e+00 |
| format | 1 | 1 | 0.0e+00 |

### ex02

| Quantity | Multigrid | Diagonal | Relative difference |
| :--- | ---: | ---: | ---: |
| mass_relative_error | 0.0065763 | 0.00060302 | 9.1e-01 |
| checkerboard_index | 0.000119211 | 8.38805e-05 | 3.0e-01 |
| grayness | 0.268052 | 0.273079 | 1.8e-02 |
| compliance_final | 216.41 | 214.749 | 7.7e-03 |
| volume_fraction | 0.496712 | 0.499698 | 6.0e-03 |
| compliance_initial_design | 1211.31 | 1208.66 | 2.2e-03 |
| volume_target | 0.5 | 0.5 | 0.0e+00 |
| solid_components | 1 | 1 | 0.0e+00 |
| outer | 40 | 40 | 0.0e+00 |
| mass_violation | 0 | 0 | 0.0e+00 |
| inner | 50 | 50 | 0.0e+00 |
| format | 1 | 1 | 0.0e+00 |
| final_constraint_violation | 0 | 0 | 0.0e+00 |

### ex04-fsi

| Quantity | Multigrid | Diagonal | Relative difference |
| :--- | ---: | ---: | ---: |
| checkerboard_index | 1.363e-06 | 7.46334e-07 | 4.5e-01 |
| volume_violation | 0.00462153 | 0.0026673 | 4.2e-01 |
| final_constraint_violation | 0.00462149 | 0.00266728 | 4.2e-01 |
| objective_final | 0.0104676 | 0.0109075 | 4.0e-02 |
| c_mech | 64.6462 | 67.3633 | 4.0e-02 |
| drag | 13.0768 | 13.1723 | 7.2e-03 |
| volume_fraction | 0.101309 | 0.101508 | 2.0e-03 |
| volume_target | 0.10178 | 0.10178 | 1.5e-07 |
| objective_initial_design | 0.394714 | 0.394713 | 9.1e-08 |
| solid_components | 1 | 1 | 0.0e+00 |
| outer | 40 | 40 | 0.0e+00 |
| inner | 40 | 40 | 0.0e+00 |
| format | 1 | 1 | 0.0e+00 |

### ex04-thermo

| Quantity | Multigrid | Diagonal | Relative difference |
| :--- | ---: | ---: | ---: |
| volume_violation | 0 | 0.00114882 | 1.0e+00 |
| final_constraint_violation | 0 | 0.00114897 | 1.0e+00 |
| checkerboard_index | 0.000468045 | 0.000408132 | 1.3e-01 |
| t_max | 13.2637 | 13.3275 | 4.8e-03 |
| volume_fraction | 0.399628 | 0.40046 | 2.1e-03 |
| c_thermal | 10.3355 | 10.3304 | 4.9e-04 |
| c_mech | 96.9964 | 97.0204 | 2.5e-04 |
| objective_final | 2.28531 | 2.28514 | 7.8e-05 |
| objective_initial_design | 6.79058 | 6.79058 | 1.8e-13 |
| volume_target | 0.4 | 0.4 | 0.0e+00 |
| solid_components | 8 | 8 | 0.0e+00 |
| outer | 40 | 40 | 0.0e+00 |
| inner | 40 | 40 | 0.0e+00 |
| format | 1 | 1 | 0.0e+00 |

### ex05-quick

| Quantity | Multigrid | Diagonal | Relative difference |
| :--- | ---: | ---: | ---: |
| mesh.min_face_area | 1.26015e-10 | 1.50352e-11 | 8.8e-01 |
| volume_violation | 0.000146747 | 0.0001477 | 6.5e-03 |
| final_constraint_violation | 0.000149012 | 0.000148773 | 1.6e-03 |
| compliance_final | 208.513 | 208.514 | 6.6e-06 |
| mesh.area | 6.02962 | 6.02962 | 9.7e-07 |
| volume_fraction | 0.250037 | 0.250037 | 9.5e-07 |
| mesh.volume | 0.490328 | 0.490327 | 3.0e-07 |
| compliance_initial_design | 346.925 | 346.925 | 3.3e-14 |
| volume_target | 0.25 | 0.25 | 0.0e+00 |
| solid_components | 1 | 1 | 0.0e+00 |
| outer | 20 | 20 | 0.0e+00 |
| mesh.vertices | 8294 | 8294 | 0.0e+00 |
| mesh.faces | 16584 | 16584 | 0.0e+00 |
| mesh.euler_characteristic | 2 | 2 | 0.0e+00 |
| mesh.edges | 24876 | 24876 | 0.0e+00 |
| mesh.degenerate_faces | 0 | 0 | 0.0e+00 |
| mesh.components | 1 | 1 | 0.0e+00 |
| inner | 30 | 30 | 0.0e+00 |
| format | 1 | 1 | 0.0e+00 |
