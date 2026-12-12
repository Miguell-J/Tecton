# Example studies with the multigrid and with the diagonal preconditioner

| Study | Verdict, multigrid | Verdict, diagonal | Criteria that differ | Time, multigrid (s) | Time, diagonal (s) | Faster by |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| ex01 | rejected | rejected | none | 111 | 241 | 2.2x |
| ex01-connected | accepted | accepted | none | 147 | 274 | 1.9x |
| ex02 | accepted | accepted | none | 270 | 714 | 2.6x |
| ex04-fsi | accepted | accepted | none | 1469 | 1052 | 0.7x |
| ex04-thermo | rejected | rejected | none | 155 | 328 | 2.1x |
| ex05-quick | accepted | accepted | none | 94 | 223 | 2.4x |

All verdicts and all acceptance criteria equal: **yes**.

## ex01

| Quantity | Multigrid | Diagonal | Relative difference |
| :--- | ---: | ---: | ---: |
| checkerboard_index | 5.66123e-06 | 0.000107037 | 9.5e-01 |
| final_constraint_violation | 0.00123334 | 0.0068312 | 8.2e-01 |
| volume_violation | 0.00123336 | 0.00683123 | 8.2e-01 |
| solid_components | 24 | 19 | 2.1e-01 |
| t_max_final | 4.48561 | 4.36152 | 2.8e-02 |
| compliance_final | 2.16666 | 2.13526 | 1.4e-02 |
| grayness | 0.293259 | 0.295621 | 8.0e-03 |
| volume_fraction | 0.30037 | 0.302049 | 5.6e-03 |
| compliance_initial_design | 24.4763 | 24.4763 | 3.7e-14 |
| volume_target | 0.3 | 0.3 | 0.0e+00 |
| outer | 40 | 40 | 0.0e+00 |
| inner | 50 | 50 | 0.0e+00 |

## ex01-connected

| Quantity | Multigrid | Diagonal | Relative difference |
| :--- | ---: | ---: | ---: |
| volume_violation | 0.0032619 | 0 | 1.0e+00 |
| final_constraint_violation | 0.00326188 | 0 | 1.0e+00 |
| checkerboard_index | 0.000702983 | 8.09772e-05 | 8.8e-01 |
| t_max_final | 5.02574 | 4.82791 | 3.9e-02 |
| volume_fraction | 0.300979 | 0.298853 | 7.1e-03 |
| grayness | 0.294728 | 0.292668 | 7.0e-03 |
| compliance_final | 2.34743 | 2.33192 | 6.6e-03 |
| compliance_initial_design | 24.4099 | 24.4763 | 2.7e-03 |
| volume_target | 0.3 | 0.3 | 0.0e+00 |
| solid_components | 1 | 1 | 0.0e+00 |
| outer | 40 | 40 | 0.0e+00 |
| inner | 50 | 50 | 0.0e+00 |

## ex02

| Quantity | Multigrid | Diagonal | Relative difference |
| :--- | ---: | ---: | ---: |
| mass_violation | 0 | 0.0013113 | 1.0e+00 |
| final_constraint_violation | 0 | 0.0013113 | 1.0e+00 |
| mass_relative_error | 0.00191689 | 0.0013113 | 3.2e-01 |
| checkerboard_index | 8.53312e-05 | 0.000120709 | 2.9e-01 |
| grayness | 0.273787 | 0.263831 | 3.6e-02 |
| volume_fraction | 0.499042 | 0.500656 | 3.2e-03 |
| compliance_final | 215.075 | 215.177 | 4.7e-04 |
| compliance_initial_design | 1209.61 | 1209.35 | 2.2e-04 |
| volume_target | 0.5 | 0.5 | 0.0e+00 |
| solid_components | 1 | 1 | 0.0e+00 |
| outer | 40 | 40 | 0.0e+00 |
| inner | 50 | 50 | 0.0e+00 |

## ex04-fsi

| Quantity | Multigrid | Diagonal | Relative difference |
| :--- | ---: | ---: | ---: |
| volume_violation | 0.0043861 | 0.000421576 | 9.0e-01 |
| final_constraint_violation | 0.00438614 | 0.000421638 | 9.0e-01 |
| checkerboard_index | 1.51902e-05 | 3.53881e-05 | 5.7e-01 |
| c_mech | 66.0476 | 66.7058 | 9.9e-03 |
| objective_final | 0.0106945 | 0.010801 | 9.9e-03 |
| volume_fraction | 0.102226 | 0.101823 | 3.9e-03 |
| drag | 13.1416 | 13.1879 | 3.5e-03 |
| volume_target | 0.10178 | 0.10178 | 3.7e-07 |
| objective_initial_design | 0.394714 | 0.394714 | 2.3e-07 |
| solid_components | 1 | 1 | 0.0e+00 |
| outer | 40 | 40 | 0.0e+00 |
| inner | 40 | 40 | 0.0e+00 |

## ex04-thermo

| Quantity | Multigrid | Diagonal | Relative difference |
| :--- | ---: | ---: | ---: |
| solid_components | 7 | 10 | 3.0e-01 |
| checkerboard_index | 0.000283217 | 0.000244521 | 1.4e-01 |
| t_max | 13.3721 | 13.3299 | 3.2e-03 |
| c_thermal | 10.418 | 10.3879 | 2.9e-03 |
| objective_final | 2.30058 | 2.29582 | 2.1e-03 |
| volume_fraction | 0.398832 | 0.399613 | 2.0e-03 |
| c_mech | 97.5465 | 97.4031 | 1.5e-03 |
| objective_initial_design | 6.79227 | 6.7868 | 8.0e-04 |
| volume_violation | 0 | 0 | 0.0e+00 |
| volume_target | 0.4 | 0.4 | 0.0e+00 |
| outer | 40 | 40 | 0.0e+00 |
| inner | 40 | 40 | 0.0e+00 |
| final_constraint_violation | 0 | 0 | 0.0e+00 |

## ex05-quick

| Quantity | Multigrid | Diagonal | Relative difference |
| :--- | ---: | ---: | ---: |
| volume_violation | 0.000141025 | 0 | 1.0e+00 |
| final_constraint_violation | 0.000139713 | 0 | 1.0e+00 |
| mesh.min_face_area | 3.07785e-11 | 1.01236e-08 | 1.0e+00 |
| compliance_final | 208.46 | 208.614 | 7.4e-04 |
| mesh.volume | 0.490362 | 0.490123 | 4.9e-04 |
| volume_fraction | 0.250035 | 0.249933 | 4.1e-04 |
| mesh.area | 6.03097 | 6.02891 | 3.4e-04 |
| mesh.faces | 16592 | 16588 | 2.4e-04 |
| mesh.edges | 24888 | 24882 | 2.4e-04 |
| mesh.vertices | 8298 | 8296 | 2.4e-04 |
| compliance_initial_design | 346.925 | 346.925 | 3.3e-16 |
| volume_target | 0.25 | 0.25 | 0.0e+00 |
| solid_components | 1 | 1 | 0.0e+00 |
| outer | 20 | 20 | 0.0e+00 |
| mesh.euler_characteristic | 2 | 2 | 0.0e+00 |
| mesh.degenerate_faces | 0 | 0 | 0.0e+00 |
| mesh.components | 1 | 1 | 0.0e+00 |
| inner | 30 | 30 | 0.0e+00 |
