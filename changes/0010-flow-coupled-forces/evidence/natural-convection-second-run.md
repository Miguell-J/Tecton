# When does the two-way coupling of flow and heat converge?

Grid 8 x 4, through-flow of unit velocity, viscosity 0.2, random density (seed 63), heat source 1,
temperature fixed on the lower wall. Buoyancy is the Boussinesq coefficient times unit gravity.
A sweep is one pass of the Gauss-Seidel fixed point over the two modules.

| Flow | Buoyancy | Relaxation | Sweep limit | Converged | Sweeps | Krylov iterations | Residual | Gradient finite |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | :--- |
| Stokes | 0.5 | 1 | 100 | True | 4 | 329 | 1.1e-11 | True |
| Stokes | 0.5 | 0.5 | 100 | True | 31 | 4182 | 3.8e-08 | True |
| Stokes | 0.5 | 0.5 | 400 | True | 31 | 4182 | 3.8e-08 | True |
| Stokes | 0.5 | 0.25 | 100 | True | 70 | 9286 | 1.2e-07 | True |
| Stokes | 0.5 | 0.25 | 400 | True | 70 | 9286 | 1.2e-07 | True |
| Stokes | 0.05 | 1 | 100 | True | 3 | 246 | 2.3e-11 | True |
| Stokes | 0.05 | 0.5 | 100 | True | 31 | 2530 | 1.5e-08 | True |
| Stokes | 0.05 | 0.5 | 400 | True | 31 | 2530 | 1.5e-08 | True |
| Stokes | 0.05 | 0.25 | 100 | True | 70 | 5717 | 5.6e-08 | True |
| Stokes | 0.05 | 0.25 | 400 | True | 70 | 5717 | 5.6e-08 | True |
| Stokes | 0 | 1 | 100 | True | 2 | 162 | 1.3e-13 | True |
| Stokes | 0 | 0.5 | 100 | True | 31 | 2534 | 1.4e-08 | True |
| Stokes | 0 | 0.5 | 400 | True | 31 | 2534 | 1.4e-08 | True |
| Stokes | 0 | 0.25 | 100 | True | 70 | 5716 | 5.5e-08 | True |
| Stokes | 0 | 0.25 | 400 | True | 70 | 5716 | 5.5e-08 | True |
| Navier-Stokes | 0.5 | 1 | 100 | False | 3 | 2334 | nan | False |
| Navier-Stokes | 0.5 | 0.5 | 100 | False | 21 | 5674 | nan | False |
| Navier-Stokes | 0.5 | 0.5 | 400 | False | 21 | 5674 | nan | False |
| Navier-Stokes | 0.5 | 0.25 | 100 | False | 47 | 9668 | nan | False |
| Navier-Stokes | 0.5 | 0.25 | 400 | False | 47 | 9668 | nan | False |
| Navier-Stokes | 0.05 | 1 | 100 | False | 3 | 2340 | nan | False |
| Navier-Stokes | 0.05 | 0.5 | 100 | False | 20 | 5198 | nan | False |
| Navier-Stokes | 0.05 | 0.5 | 400 | False | 20 | 5198 | nan | False |
| Navier-Stokes | 0.05 | 0.25 | 100 | False | 46 | 9906 | nan | False |
| Navier-Stokes | 0.05 | 0.25 | 400 | False | 46 | 9906 | nan | False |
| Navier-Stokes | 0 | 1 | 100 | False | 2 | 2183 | nan | False |
| Navier-Stokes alone, no coupling | | | | True | 3 | 198 | 2.6e-11 | |
| Navier-Stokes alone, started from its own solution | | | | False | 30 | 1957 | 1.4e-13 | |
| Navier-Stokes | 0 | 0.5 | 100 | False | 19 | 5036 | nan | False |
| Navier-Stokes | 0 | 0.5 | 400 | False | 19 | 5036 | nan | False |
| Navier-Stokes | 0 | 0.25 | 100 | False | 45 | 9354 | nan | False |
| Navier-Stokes | 0 | 0.25 | 400 | False | 45 | 9354 | nan | False |
