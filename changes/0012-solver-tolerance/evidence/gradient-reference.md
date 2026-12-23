# Adjoint gradient against finite differences: which side loses accuracy?

Largest relative difference over the 12 cells of each test, step 1e-6. Defaults used for each
side: now (1e-08, 1e-07), before change 0012 (1e-10, 1e-09), tighter (1e-12, 1e-09) (Krylov tolerance, Newton target).

| Test | Threshold | Gradient now, differences now | Gradient now, differences before | Gradient now, differences tighter | Both tighter | Gradient now against gradient tighter |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| test_diffusion_compliance_gradient[2-12] | 1e-04 | 5.7e-07 | 1.5e-07 | 9.1e-07 | 9.3e-07 | 1.6e-08 |
| test_diffusion_compliance_gradient[3-5] | 1e-04 | 3.7e-07 | 2.7e-07 | 5.9e-07 | 5.9e-07 | 2.5e-08 |
| test_diffusion_non_self_adjoint_objective_gradient | 1e-04 | 1.6e-07 | 4.0e-07 | 3.3e-07 | 3.3e-07 | 1.1e-08 |
| test_diffusion_advection_gradient_nonsymmetric_adjoint | 1e-04 | 8.2e-06 | 2.7e-06 | 3.2e-06 | 3.0e-06 | 2.0e-07 |
| test_diffusion_gradient_wrt_coupled_source_field | 1e-04 | 7.4e-08 | 6.9e-08 | 9.0e-08 | 9.2e-08 | 1.6e-09 |
| test_elasticity_compliance_gradient[2-n0] | 1e-04 | 5.2e-06 | 5.2e-06 | 5.2e-06 | 5.2e-06 | 1.2e-08 |
| test_elasticity_compliance_gradient[3-n1] | 1e-04 | 2.1e-04 | 7.4e-06 | 6.7e-08 | 6.9e-08 | 3.1e-09 |
| test_elasticity_stress_pnorm_and_design_dependent_thermal_load | 1e-04 | 8.5e-04 | 2.1e-06 | 1.4e-07 | 1.4e-07 | 2.8e-09 |
| test_elasticity_gradient_wrt_coupled_temperature | 1e-04 | 2.7e-07 | 1.9e-07 | 2.1e-07 | 2.1e-07 | 4.8e-09 |
| test_fluid_dissipation_and_drag_gradient[stokes] | 1e-04 | 1.6e-08 | 1.5e-06 | 1.7e-08 | 1.3e-08 | 6.6e-09 |
| test_fluid_dissipation_and_drag_gradient[navier-stokes] | 1e-04 | 6.4e-08 | 6.3e-08 | 6.0e-08 | 4.3e-09 | 6.3e-08 |
| test_coupled_cascade_thermal_to_mechanical_gradient | 1e-03 | 5.5e-06 | 7.9e-06 | 6.2e-07 | 6.3e-07 | 2.0e-08 |
| test_coupled_cascade_fluid_to_structure_gradient | 1e-03 | 4.1e-07 | 3.8e-07 | 2.5e-07 | 7.6e-08 | 1.7e-07 |
| test_coupled_bidirectional_fixed_point_gradient | 1e-03 | 7.8e-07 | 9.3e-07 | 8.9e-07 | 8.9e-07 | 6.0e-10 |
| test_coupled_bidirectional_fluid_thermal_gradient | 1e-03 | 1.9e-07 | 1.9e-07 | 1.9e-07 | 4.6e-09 | 1.9e-07 |
| test_coupled_cascade_lorentz_force_gradient[stokes] | 1e-03 | 2.4e-07 | 6.2e-09 | 2.9e-07 | 2.9e-07 | 7.4e-09 |
| test_coupled_cascade_lorentz_force_gradient[navier-stokes] | 1e-03 | 1.7e-07 | 1.7e-07 | 1.7e-07 | 9.0e-09 | 1.7e-07 |
| test_coupled_natural_convection_navier_stokes_gradient | 1e-03 | 1.4e-07 | 1.4e-07 | 1.4e-07 | 3.9e-09 | 1.4e-07 |
