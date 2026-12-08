# Warm start measurement, MBB study, preset `full`

Grid (120, 40), 40 outer iterations of 50 steps, seed 0, Krylov method `cg`, relative tolerance 1e-10. Wall time 1485 s.

Cold: zero start, as today. Warm: start from the previous step's solution, same stopping
threshold as the cold solve (alternative C of DR-0002). Theta is the residual of the warm
starting point divided by the residual of the cold starting point.

| Steps | Count | Mean cold iterations | Mean warm iterations | Iterations saved | Median theta |
| :--- | ---: | ---: | ---: | ---: | ---: |
| All | 1999 | 1329 | 1308 | 1.5 % | 3.73e-02 |
| Within an outer iteration | 1960 | 1329 | 1308 | 1.5 % | 3.70e-02 |
| First step after a continuation change | 39 | 1339 | 1322 | 1.2 % | 4.45e-02 |

All solves converged: True. Largest relative distance between the cold and warm solutions: 3.90e-11.

| Outer iteration | Mean cold | Mean warm | Saved |
| ---: | ---: | ---: | ---: |
| 0 | 826 | 765 | 7.3 % |
| 1 | 904 | 873 | 3.5 % |
| 2 | 957 | 932 | 2.6 % |
| 3 | 1022 | 1005 | 1.6 % |
| 4 | 1148 | 1131 | 1.5 % |
| 5 | 1262 | 1247 | 1.2 % |
| 6 | 1326 | 1313 | 0.9 % |
| 7 | 1368 | 1354 | 1.0 % |
| 8 | 1382 | 1369 | 0.9 % |
| 9 | 1384 | 1375 | 0.7 % |
| 10 | 1403 | 1395 | 0.6 % |
| 11 | 1406 | 1396 | 0.8 % |
| 12 | 1375 | 1361 | 1.0 % |
| 13 | 1386 | 1372 | 1.0 % |
| 14 | 1383 | 1367 | 1.2 % |
| 15 | 1386 | 1373 | 1.0 % |
| 16 | 1372 | 1357 | 1.2 % |
| 17 | 1378 | 1364 | 1.0 % |
| 18 | 1390 | 1376 | 1.0 % |
| 19 | 1387 | 1369 | 1.3 % |
| 20 | 1378 | 1361 | 1.2 % |
| 21 | 1391 | 1374 | 1.2 % |
| 22 | 1382 | 1363 | 1.4 % |
| 23 | 1389 | 1370 | 1.3 % |
| 24 | 1382 | 1363 | 1.4 % |
| 25 | 1390 | 1370 | 1.5 % |
| 26 | 1393 | 1372 | 1.5 % |
| 27 | 1383 | 1362 | 1.6 % |
| 28 | 1386 | 1364 | 1.6 % |
| 29 | 1383 | 1360 | 1.7 % |
| 30 | 1382 | 1358 | 1.8 % |
| 31 | 1381 | 1356 | 1.8 % |
| 32 | 1389 | 1363 | 1.8 % |
| 33 | 1388 | 1363 | 1.8 % |
| 34 | 1383 | 1355 | 2.0 % |
| 35 | 1386 | 1358 | 2.0 % |
| 36 | 1385 | 1357 | 2.0 % |
| 37 | 1383 | 1354 | 2.1 % |
| 38 | 1385 | 1356 | 2.1 % |
| 39 | 1383 | 1354 | 2.1 % |
