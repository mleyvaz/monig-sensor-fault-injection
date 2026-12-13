# Amendment 4.3: discretisation diagnostics (DS_dempster on self-reported-variance masses)

| system / setting | cells | RMSE 256 | 4096 | 256 recentred | 4096 recentred | analytic PW | median | cells |RMSE256-4096|<=5% | rows |dev PW|<=tol | max-bin mass>0.999 | adequate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Intel|base | 213 | 7.67 | 1.70 | 5.31 | 1.63 | 1.46 | 1.28 | 0.775 | 0.850 | 0.022 | False |
| Intel|maj_step_5 | 213 | 26.33 | 10.62 | 20.94 | 10.67 | 10.62 | 9.33 | 0.587 | 0.375 | 0.218 | False |
| Intel|step_10 | 1065 | 151.58 | 19.87 | 33.57 | 13.13 | 11.99 | 1.45 | 0.625 | 0.426 | 0.214 | False |
| SensEURCity|base | 96 | 38.90 | 7.90 | 39.34 | 8.15 | 6.67 | 6.14 | 0.604 | 0.609 | 0.482 | False |
| SensEURCity|maj_step_5 | 96 | 48.04 | 10.02 | 51.55 | 10.34 | 9.13 | 7.41 | 0.490 | 0.413 | 0.670 | False |
| SensEURCity|step_10 | 1344 | 79.48 | 11.63 | 80.09 | 12.11 | 8.47 | 6.17 | 0.551 | 0.509 | 0.602 | False |
