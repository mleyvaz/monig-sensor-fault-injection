# Tables of the article

**Table 1.** Mean excess RMSE (°C) in the building network (1,065 cells per single-source setting; 213 per majority setting). ν down: cells in which the injected source's evidence fell (several sources: median over them); Gate: share of injected rows removed by the gate. Belief-function rules on the corrected frame; agreement scale c_k from validation rows. †Fixed-SD masses (exploratory)

| Fault | m | ν down (%) | Gate (%) | MoNIG | Mean | Median | Huber | Gate + median | B–I | Dempster | Murphy | Deng | Agree. disc. | Agree. disc.† |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Step | 2 | 28 | 14 | 0.81 | 0.53 | 0.07 | 0.13 | 0.07 | 0.24 | 1.40 | 1.34 | 1.32 | 0.57 | 0.20 |
| Step | 5 | 14 | 69 | 3.23 | 1.76 | 0.09 | 0.20 | 0.04 | 0.24 | 4.27 | 3.83 | 3.74 | 1.89 | 0.40 |
| Step | 10 | 12 | 98 | 8.42 | 3.83 | 0.17 | 0.31 | 0.02 | 0.18 | 10.5 | 9.22 | 8.94 | 4.04 | 0.63 |
| Spikes | 10 | 0 | 7 | 1.48 | 0.56 | 0.02 | 0.03 | 0.00 | 0.02 | 1.92 | 1.66 | 1.60 | 0.63 | 0.10 |
| Drift | 10 | 15 | 59 | 4.33 | 2.10 | 0.11 | 0.20 | 0.05 | 0.27 | 5.73 | 4.98 | 4.82 | 2.17 | 0.41 |
| Stuck | – | 48 | 4 | 0.07 | 0.06 | -0.01 | 0.01 | 0.00 | 0.07 | 0.15 | 0.15 | 0.15 | 0.08 | 0.02 |
| Majority step | 5 | 5 | 71 | 9.05 | 7.26 | 8.05 | 7.36 | 2.23 | 6.28 | 9.16 | 9.15 | 9.12 | 8.51 | 7.22 |
| Majority drift | 5 | 16 | 30 | 4.99 | 4.16 | 4.96 | 4.49 | 3.08 | 4.27 | 5.26 | 5.28 | 5.26 | 5.08 | 4.45 |

**Table 2.** Mean excess RMSE (µg/m³) in SensEURCity (1,344 cells per single-source setting; 96 per majority setting). Columns as in Table 1

| Fault | m | ν down (%) | Gate (%) | MoNIG | Mean | Median | Huber | Gate + median | B–I | Dempster | Murphy | Deng | Agree. disc. | Agree. disc.† |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Step | 2 | 54 | 4 | 0.07 | 0.04 | 0.01 | 0.02 | 0.01 | 0.03 | 0.04 | 0.06 | 0.06 | 0.10 | 0.00 |
| Step | 5 | 61 | 8 | 0.34 | 0.13 | 0.02 | 0.03 | 0.01 | 0.03 | 0.28 | 0.34 | 0.33 | 0.23 | 0.01 |
| Step | 10 | 71 | 67 | 1.25 | 0.38 | 0.03 | 0.05 | 0.05 | 0.00 | 1.80 | 1.64 | 1.61 | 0.45 | 0.03 |
| Spikes | 10 | 0 | 7 | 0.15 | 0.03 | 0.00 | 0.00 | 0.00 | 0.00 | 0.26 | 0.23 | 0.23 | 0.06 | 0.00 |
| Drift | 10 | 64 | 19 | 0.54 | 0.17 | 0.03 | 0.03 | 0.03 | 0.03 | 0.68 | 0.66 | 0.65 | 0.26 | 0.02 |
| Stuck | – | 48 | 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Majority step | 5 | 77 | 6 | 2.56 | 2.42 | 1.27 | 1.56 | 1.23 | 1.21 | 2.46 | 2.49 | 2.46 | 2.81 | 1.21 |
| Majority drift | 5 | 71 | 4 | 1.29 | 1.60 | 1.06 | 1.19 | 1.06 | 1.09 | 1.22 | 1.34 | 1.32 | 2.05 | 1.00 |

**Table 3.** Absolute accuracy under a ten-SD step on one source: mean RMSE over cells without and with the fault, mean 95th percentile and largest absolute error, share of valid outputs and share of rows within τ (the median 95 % validation error of the sources) under the fault. Units: °C and µg/m³

| Network | Rule | Clean RMSE | Faulty RMSE | p95 | Max | Valid (%) | Within τ (%) |
|---|---|---|---|---|---|---|---|
| Building network | MoNIG | 1.68 | 10.1 | 11.7 | 83.1 | 100.0 | 39.4 |
|  | Mean | 1.70 | 5.52 | 6.73 | 42.2 | 100.0 | 45.9 |
|  | Median | 1.28 | 1.45 | 2.32 | 33.9 | 100.0 | 86.8 |
|  | Huber | 1.30 | 1.61 | 2.58 | 30.2 | 100.0 | 85.1 |
|  | Gate + median | 1.26 | 1.28 | 2.03 | 12.9 | 99.9 | 88.7 |
|  | B–I | 1.21 | 1.39 | 2.24 | 38.9 | 100.0 | 88.5 |
|  | Agree. disc. | 1.39 | 5.43 | 7.87 | 53.3 | 100.0 | 56.4 |
|  | Agree. disc.† | 1.31 | 1.94 | 3.16 | 82.3 | 100.0 | 83.2 |
| SensEURCity | MoNIG | 6.66 | 7.91 | 12.1 | 71.9 | 100.0 | 73.3 |
|  | Mean | 6.29 | 6.67 | 10.1 | 53.2 | 100.0 | 77.4 |
|  | Median | 6.14 | 6.17 | 9.66 | 53.1 | 100.0 | 80.8 |
|  | Huber | 6.21 | 6.26 | 9.65 | 52.9 | 100.0 | 80.2 |
|  | Gate + median | 6.15 | 6.19 | 9.72 | 53.1 | 98.4 | 80.7 |
|  | B–I | 6.38 | 6.37 | 9.83 | 53.5 | 100.0 | 79.6 |
|  | Agree. disc. | 6.16 | 6.61 | 10.4 | 69.1 | 100.0 | 79.5 |
|  | Agree. disc.† | 6.19 | 6.21 | 9.76 | 53.1 | 100.0 | 80.6 |

**Table 4.** Fixed-mass decomposition (exploratory, corrected frame): mean excess RMSE of gate + median and difference of each variant from it with 95 % window-bootstrap intervals, for a ten-SD step and ten-SD spikes on one source, and clean RMSE. BN: building network (°C); SEC: SensEURCity (µg/m³)

| Masses and discount | BN step | BN spikes | BN clean | SEC step | SEC spikes | SEC clean |
|---|---|---|---|---|---|---|
| Gate + median (reference) | 0.02 | 0.00 | 1.26 | 0.05 | 0.00 | 6.15 |
| Fixed SD, no discount | 4.19 [3.46, 4.93] | 0.69 [0.56, 0.84] | 1.17 | 0.36 [0.25, 0.47] | 0.03 [0.02, 0.04] | 6.33 |
| Fixed SD, agreement (test-row c_k) | 0.13 [0.06, 0.22] | 0.02 [0.01, 0.03] | 1.23 | -0.03 [-0.08, 0.02] | 0.00 [0.00, 0.00] | 6.24 |
| Fixed SD, agreement (validation c_k) | 0.61 [0.33, 0.95] | 0.09 [0.04, 0.17] | 1.31 | -0.02 [-0.07, 0.02] | 0.00 [0.00, 0.00] | 6.19 |
| Common SD, agreement (validation c_k) | 0.50 [0.23, 0.84] | 0.08 [0.03, 0.16] | 1.34 | -0.02 [-0.07, 0.02] | 0.00 [0.00, 0.00] | 6.18 |
| Fixed SD, static reliability | 0.38 [0.21, 0.60] | 0.04 [0.02, 0.07] | 1.29 | 0.07 [-0.01, 0.15] | 0.01 [0.00, 0.01] | 6.75 |

**Table 5.** Pre-registered hypotheses and verdicts (step and spikes: single source; majority: common mode)

| Hypothesis | Building network | SensEURCity |
|---|---|---|
| H1 Evidence does not fall reliably (step, m ≥ 5) | Supported (14 %, 12 %) [upper bounds 17 %, 14 %] | Supported (61 %, 71 %) [upper bounds 64 %, 74 %] |
| H2 MoNIG worse than median (step, m = 10) | Supported (8.25 [7.20, 9.28]) | Supported (1.22 [0.98, 1.46]) |
| H3 Survival ratio S ≥ 0.8 (step and spikes, m = 10) | Supported (S = 0.98, 0.99) | Supported (S = 1.01, 1.00) |
| H4a Dempster, no discount, worse than median (256-bin, failed implementation) | Supported (144 [41.7, 272]) | Supported (40.5 [19.6, 65.7]) |
| H4b Agreement discounting non-inferior to gate + median (256-bin, failed implementation) | Not supported (136 [34.3, 262]) | Not supported (38.9 [18.0, 64.2]) |
| H4a re-evaluated on the corrected frame | Supported (10.4 [8.52, 12.2]) | Supported (1.77 [1.23, 2.29]) |
| H4b re-evaluated (corrected frame, validation c_k) | Not supported (4.02 [3.38, 4.68]; bound 1.68) | Not supported (0.40 [0.19, 0.66]; bound 0.24) |
| H5 Median loses its advantage (majority step) | Not supported (0.20 to 1.82) | Not supported (0.69 to 1.96) |

# Tables of the supplementary material

**Table S1.** Building network: mean excess RMSE (°C) for every rule and setting, and clean RMSE. Rows marked 256 use the pre-registered 256-bin frame, which is numerically inadequate (main text, Section 4.3); test c_k: agreement scale from out-of-window test rows (offline sensitivity analysis); †fixed-SD masses

| Rule | step 2 | step 5 | step 10 | spikes 2 | spikes 5 | spikes 10 | drift 2 | drift 5 | drift 10 | stuck 0 | maj. step 5 | maj. drift 5 | Clean RMSE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MoNIG | 0.81 | 3.23 | 8.42 | 0.11 | 0.49 | 1.48 | 0.36 | 1.61 | 4.33 | 0.07 | 9.05 | 4.99 | 1.68 |
| Mean | 0.53 | 1.76 | 3.83 | 0.06 | 0.23 | 0.56 | 0.24 | 0.91 | 2.10 | 0.06 | 7.26 | 4.16 | 1.70 |
| Median | 0.07 | 0.09 | 0.17 | 0.01 | 0.01 | 0.02 | 0.05 | 0.07 | 0.11 | -0.01 | 8.05 | 4.96 | 1.28 |
| Huber | 0.13 | 0.20 | 0.31 | 0.01 | 0.02 | 0.03 | 0.07 | 0.14 | 0.20 | 0.01 | 7.36 | 4.49 | 1.30 |
| Gate + median | 0.07 | 0.04 | 0.02 | 0.01 | 0.01 | 0.00 | 0.05 | 0.06 | 0.05 | 0.00 | 2.23 | 3.08 | 1.26 |
| B–I | 0.24 | 0.24 | 0.18 | 0.03 | 0.04 | 0.02 | 0.20 | 0.23 | 0.27 | 0.07 | 6.28 | 4.27 | 1.21 |
| Dempster | 1.40 | 4.27 | 10.5 | 0.21 | 0.69 | 1.92 | 0.61 | 2.37 | 5.73 | 0.15 | 9.16 | 5.26 | 1.46 |
| Murphy | 1.34 | 3.83 | 9.22 | 0.19 | 0.61 | 1.66 | 0.58 | 2.15 | 4.98 | 0.15 | 9.15 | 5.28 | 1.38 |
| Deng | 1.32 | 3.74 | 8.94 | 0.19 | 0.59 | 1.60 | 0.57 | 2.10 | 4.82 | 0.15 | 9.12 | 5.26 | 1.37 |
| Agree. disc. | 0.57 | 1.89 | 4.04 | 0.07 | 0.26 | 0.63 | 0.26 | 0.98 | 2.17 | 0.08 | 8.51 | 5.08 | 1.39 |
| Agree. disc.† | 0.20 | 0.40 | 0.63 | 0.03 | 0.07 | 0.10 | 0.11 | 0.25 | 0.41 | 0.02 | 7.22 | 4.45 | 1.31 |
| Dempster, closed form | 1.40 | 4.27 | 10.5 | 0.21 | 0.69 | 1.92 | 0.61 | 2.37 | 5.73 | 0.15 | 9.16 | 5.26 | 1.46 |
| Agree. disc. (test c_k) | 0.83 | 1.43 | 1.84 | 0.11 | 0.20 | 0.26 | 0.38 | 0.96 | 1.34 | 0.13 | 8.57 | 5.02 | 1.28 |
| Agree. disc.† (test c_k) | 0.10 | 0.08 | 0.16 | 0.01 | 0.01 | 0.02 | 0.10 | 0.10 | 0.12 | 0.02 | 7.81 | 4.88 | 1.23 |
| Dempster† | 0.80 | 2.12 | 4.21 | 0.10 | 0.32 | 0.70 | 0.40 | 1.21 | 2.46 | 0.13 | 7.46 | 4.39 | 1.17 |
| Agree. disc., common SD | 0.17 | 0.33 | 0.52 | 0.02 | 0.06 | 0.09 | 0.10 | 0.21 | 0.34 | 0.01 | 7.29 | 4.52 | 1.34 |
| Static reliability† | 0.46 | 0.37 | 0.41 | 0.06 | 0.05 | 0.04 | 0.30 | 0.41 | 0.42 | 0.07 | 7.48 | 4.66 | 1.29 |
| Dempster, 256 bins | 3.16 | 18.9 | 144 | 0.54 | 3.06 | 24.9 | 1.39 | 8.32 | 54.6 | 1.54 | 18.7 | 10.0 | 7.67 |
| Agree. disc., 256 (test c_k) | 2.88 | 17.1 | 136 | 0.50 | 2.76 | 23.5 | 1.28 | 7.52 | 51.1 | 1.52 | 16.7 | 9.39 | 7.50 |
| Agree. disc., 256 | 1.33 | 9.54 | 100 | 0.24 | 1.42 | 16.0 | 0.49 | 4.17 | 37.3 | 0.86 | 9.09 | 5.55 | 4.38 |
| Murphy, 256 | 3.31 | 18.6 | 140 | 0.55 | 3.03 | 24.3 | 1.52 | 8.23 | 53.3 | 1.65 | 19.7 | 10.6 | 8.06 |
| Deng, 256 | 3.11 | 17.6 | 135 | 0.52 | 2.84 | 23.0 | 1.44 | 7.79 | 51.2 | 1.64 | 18.7 | 10.1 | 7.94 |
| Agree. disc.†, 256 (test c_k) | 0.11 | 0.05 | 0.09 | 0.02 | 0.01 | 0.01 | 0.11 | 0.09 | 0.09 | 0.03 | 7.71 | 4.87 | 1.23 |
| Agree. disc.†, 256 | 0.18 | 0.35 | 0.54 | 0.02 | 0.06 | 0.09 | 0.10 | 0.22 | 0.35 | 0.01 | 7.36 | 4.58 | 1.28 |

**Table S2.** SensEURCity: mean excess RMSE (µg/m³) for every rule and setting, and clean RMSE. Rows marked 256 use the pre-registered 256-bin frame, which is numerically inadequate (main text, Section 4.3); test c_k: agreement scale from out-of-window test rows (offline sensitivity analysis); †fixed-SD masses

| Rule | step 2 | step 5 | step 10 | spikes 2 | spikes 5 | spikes 10 | drift 2 | drift 5 | drift 10 | stuck 0 | maj. step 5 | maj. drift 5 | Clean RMSE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MoNIG | 0.07 | 0.34 | 1.25 | 0.01 | 0.03 | 0.15 | 0.03 | 0.15 | 0.54 | 0.00 | 2.56 | 1.29 | 6.66 |
| Mean | 0.04 | 0.13 | 0.38 | 0.00 | 0.01 | 0.03 | 0.01 | 0.07 | 0.17 | 0.00 | 2.42 | 1.60 | 6.29 |
| Median | 0.01 | 0.02 | 0.03 | 0.00 | 0.00 | 0.00 | 0.01 | 0.02 | 0.03 | 0.00 | 1.27 | 1.06 | 6.14 |
| Huber | 0.02 | 0.03 | 0.05 | 0.00 | 0.00 | 0.00 | 0.01 | 0.02 | 0.03 | 0.00 | 1.56 | 1.19 | 6.21 |
| Gate + median | 0.01 | 0.01 | 0.05 | 0.00 | 0.00 | 0.00 | 0.01 | 0.02 | 0.03 | 0.00 | 1.23 | 1.06 | 6.15 |
| B–I | 0.03 | 0.03 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 0.03 | 0.03 | 0.00 | 1.21 | 1.09 | 6.38 |
| Dempster | 0.04 | 0.28 | 1.80 | 0.01 | 0.04 | 0.26 | 0.02 | 0.14 | 0.68 | 0.00 | 2.46 | 1.22 | 6.67 |
| Murphy | 0.06 | 0.34 | 1.64 | 0.01 | 0.04 | 0.23 | 0.03 | 0.16 | 0.66 | 0.00 | 2.49 | 1.34 | 6.72 |
| Deng | 0.06 | 0.33 | 1.61 | 0.01 | 0.04 | 0.23 | 0.03 | 0.16 | 0.65 | 0.00 | 2.46 | 1.32 | 6.71 |
| Agree. disc. | 0.10 | 0.23 | 0.45 | 0.01 | 0.03 | 0.06 | 0.05 | 0.14 | 0.26 | 0.00 | 2.81 | 2.05 | 6.16 |
| Agree. disc.† | 0.00 | 0.01 | 0.03 | 0.00 | 0.00 | 0.00 | 0.01 | 0.01 | 0.02 | 0.00 | 1.21 | 1.00 | 6.19 |
| Dempster, closed form | 0.04 | 0.28 | 1.80 | 0.01 | 0.04 | 0.26 | 0.02 | 0.14 | 0.68 | 0.00 | 2.46 | 1.22 | 6.67 |
| Agree. disc. (test c_k) | 0.09 | 0.21 | 0.40 | 0.01 | 0.03 | 0.05 | 0.05 | 0.13 | 0.23 | 0.00 | 2.19 | 1.88 | 6.15 |
| Agree. disc.† (test c_k) | 0.00 | 0.01 | 0.02 | 0.00 | 0.00 | 0.00 | 0.01 | 0.01 | 0.02 | 0.00 | 1.17 | 1.04 | 6.24 |
| Dempster† | 0.04 | 0.14 | 0.40 | 0.00 | 0.01 | 0.03 | 0.02 | 0.07 | 0.18 | 0.00 | 2.45 | 1.61 | 6.33 |
| Agree. disc., common SD | 0.00 | 0.01 | 0.03 | 0.00 | 0.00 | 0.00 | 0.01 | 0.01 | 0.02 | 0.00 | 1.21 | 1.00 | 6.18 |
| Static reliability† | 0.04 | 0.10 | 0.11 | 0.00 | 0.01 | 0.01 | 0.03 | 0.06 | 0.10 | 0.01 | 1.37 | 1.02 | 6.75 |
| Dempster, 256 bins | 3.80 | 4.56 | 40.6 | 0.94 | 1.15 | 6.89 | 3.26 | 3.52 | 13.4 | -0.33 | 9.13 | 7.25 | 38.9 |
| Agree. disc., 256 (test c_k) | 3.52 | 4.33 | 39.0 | 0.90 | 1.14 | 6.70 | 3.21 | 3.37 | 12.8 | -0.32 | 5.57 | 5.68 | 38.4 |
| Agree. disc., 256 | 1.84 | 3.69 | 38.7 | 0.54 | 0.99 | 6.70 | 1.59 | 2.27 | 11.9 | -0.31 | 4.84 | 5.25 | 37.6 |
| Murphy, 256 | 3.72 | 4.34 | 39.5 | 0.93 | 1.14 | 6.78 | 3.26 | 3.40 | 13.0 | -0.33 | 5.23 | 4.97 | 38.3 |
| Deng, 256 | 3.63 | 4.32 | 39.0 | 0.92 | 1.14 | 6.70 | 3.25 | 3.37 | 12.8 | -0.33 | 5.90 | 5.27 | 38.2 |
| Agree. disc.†, 256 (test c_k) | 0.00 | 0.01 | 0.02 | 0.00 | 0.00 | 0.00 | 0.01 | 0.01 | 0.02 | 0.00 | 1.16 | 1.04 | 6.24 |
| Agree. disc.†, 256 | 0.00 | 0.01 | 0.03 | 0.00 | 0.00 | 0.00 | 0.01 | 0.01 | 0.02 | 0.00 | 1.21 | 1.00 | 6.19 |

**Table S3.** Building network: differences in mean excess RMSE (°C) with 95 % intervals from window clusters (all cells), calendar-day clusters, and window clusters within each target mote

| Setting | Difference | Window clusters | Day clusters | target 31 | target 45 | target 47 |
|---|---|---|---|---|---|---|
| step_10 | MoNIG − median | 8.25 [7.20, 9.28] | [7.24, 9.28] | 8.92 [6.80, 11.3] | 6.39 [5.28, 7.43] | 9.47 [7.90, 11.2] |
|  | Median − gate+med. | 0.15 [0.09, 0.22] | [0.09, 0.22] | 0.21 [0.09, 0.35] | 0.08 [0.04, 0.13] | 0.16 [0.05, 0.29] |
|  | Huber − median | 0.14 [0.08, 0.20] | [0.06, 0.21] | 0.23 [0.12, 0.35] | 0.05 [-0.02, 0.13] | 0.14 [0.05, 0.26] |
|  | Dempster − median | 10.4 [8.52, 12.2] | [8.40, 12.3] | 12.9 [9.23, 16.8] | 5.95 [4.78, 7.38] | 12.3 [9.30, 15.5] |
|  | Agree.-disc. − gate+med. | 4.02 [3.38, 4.68] | [3.32, 4.74] | 4.30 [3.09, 5.69] | 3.25 [2.37, 4.25] | 4.53 [3.39, 5.84] |
|  | Murphy − median | 9.05 [7.41, 10.7] | [7.25, 10.8] | 11.0 [7.87, 14.2] | 5.21 [4.05, 6.63] | 11.0 [8.11, 14.2] |
|  | Deng − median | 8.77 [7.21, 10.4] | [7.01, 10.5] | 10.5 [7.56, 13.7] | 5.09 [3.95, 6.49] | 10.8 [7.81, 13.8] |
|  | Agree.-disc.† − gate+med. | 0.61 [0.33, 0.95] | [0.22, 1.02] | 1.48 [0.70, 2.41] | 0.13 [0.07, 0.18] | 0.26 [0.11, 0.45] |
| spikes_10 | MoNIG − median | 1.46 [1.27, 1.66] | [1.26, 1.70] | 1.39 [1.06, 1.73] | 1.20 [0.93, 1.47] | 1.80 [1.44, 2.18] |
|  | Median − gate+med. | 0.01 [0.01, 0.03] | [0.01, 0.03] | 0.03 [0.01, 0.07] | 0.01 [0.00, 0.02] | 0.01 [0.00, 0.01] |
|  | Huber − median | 0.01 [0.01, 0.02] | [0.00, 0.02] | 0.02 [0.00, 0.03] | 0.00 [0.00, 0.01] | 0.01 [0.00, 0.02] |
|  | Dempster − median | 1.90 [1.56, 2.28] | [1.52, 2.29] | 2.25 [1.61, 2.91] | 1.11 [0.85, 1.42] | 2.37 [1.70, 3.08] |
|  | Agree.-disc. − gate+med. | 0.62 [0.51, 0.74] | [0.49, 0.75] | 0.63 [0.44, 0.84] | 0.51 [0.35, 0.69] | 0.72 [0.53, 0.95] |
|  | Murphy − median | 1.65 [1.33, 1.97] | [1.30, 2.03] | 1.91 [1.35, 2.48] | 0.96 [0.73, 1.25] | 2.08 [1.46, 2.74] |
|  | Deng − median | 1.59 [1.28, 1.90] | [1.25, 1.96] | 1.82 [1.29, 2.37] | 0.93 [0.71, 1.22] | 2.02 [1.41, 2.68] |
|  | Agree.-disc.† − gate+med. | 0.09 [0.04, 0.17] | [0.02, 0.17] | 0.25 [0.09, 0.46] | 0.01 [0.01, 0.02] | 0.02 [0.01, 0.03] |
| drift_10 | MoNIG − median | 4.22 [3.72, 4.74] | [3.81, 4.73] | 4.32 [3.28, 5.44] | 3.57 [2.99, 4.12] | 4.79 [4.03, 5.64] |
|  | Median − gate+med. | 0.06 [0.02, 0.10] | [0.02, 0.11] | 0.10 [0.04, 0.17] | 0.00 [-0.04, 0.03] | 0.09 [0.01, 0.19] |
|  | Huber − median | 0.10 [0.05, 0.15] | [0.04, 0.15] | 0.16 [0.08, 0.26] | 0.03 [-0.03, 0.10] | 0.11 [0.03, 0.21] |
|  | Dempster − median | 5.63 [4.80, 6.49] | [4.78, 6.55] | 6.30 [4.53, 8.16] | 3.91 [3.31, 4.59] | 6.70 [5.20, 8.32] |
|  | Agree.-disc. − gate+med. | 2.12 [1.77, 2.51] | [1.77, 2.47] | 2.22 [1.56, 2.99] | 1.79 [1.36, 2.26] | 2.37 [1.73, 3.17] |
|  | Murphy − median | 4.87 [4.12, 5.67] | [4.08, 5.75] | 5.11 [3.75, 6.60] | 3.51 [2.92, 4.19] | 6.00 [4.54, 7.61] |
|  | Deng − median | 4.72 [3.99, 5.49] | [3.96, 5.59] | 4.86 [3.59, 6.27] | 3.44 [2.86, 4.10] | 5.85 [4.42, 7.44] |
|  | Agree.-disc.† − gate+med. | 0.37 [0.18, 0.57] | [0.11, 0.65] | 0.91 [0.43, 1.47] | 0.05 [-0.02, 0.13] | 0.16 [0.04, 0.31] |
| stuck_0 | MoNIG − median | 0.08 [0.00, 0.19] | [-0.02, 0.21] | -0.02 [-0.19, 0.16] | 0.06 [-0.04, 0.17] | 0.21 [0.05, 0.43] |
|  | Median − gate+med. | -0.01 [-0.03, 0.00] | [-0.04, 0.00] | -0.03 [-0.09, 0.00] | 0.00 [-0.01, 0.01] | -0.01 [-0.04, 0.01] |
|  | Huber − median | 0.02 [-0.01, 0.06] | [-0.01, 0.06] | 0.01 [-0.03, 0.04] | 0.00 [-0.03, 0.02] | 0.06 [-0.01, 0.16] |
|  | Dempster − median | 0.16 [0.07, 0.28] | [0.09, 0.27] | 0.07 [-0.08, 0.23] | 0.11 [0.03, 0.19] | 0.31 [0.10, 0.58] |
|  | Agree.-disc. − gate+med. | 0.08 [0.02, 0.17] | [0.02, 0.17] | 0.06 [-0.05, 0.20] | 0.06 [-0.04, 0.19] | 0.13 [0.00, 0.30] |
|  | Murphy − median | 0.16 [0.07, 0.28] | [0.09, 0.27] | 0.08 [-0.07, 0.24] | 0.11 [0.03, 0.19] | 0.31 [0.09, 0.57] |
|  | Deng − median | 0.16 [0.07, 0.28] | [0.08, 0.27] | 0.07 [-0.07, 0.24] | 0.11 [0.03, 0.19] | 0.30 [0.09, 0.57] |
|  | Agree.-disc.† − gate+med. | 0.02 [-0.01, 0.05] | [-0.01, 0.05] | 0.02 [-0.03, 0.08] | 0.01 [-0.01, 0.04] | 0.03 [-0.01, 0.09] |
| maj_step_5 | MoNIG − median | 1.00 [0.20, 1.82] | [0.19, 1.83] | -0.35 [-2.05, 1.22] | 1.90 [0.55, 3.49] | 1.38 [0.36, 2.45] |
|  | Median − gate+med. | 5.82 [4.38, 7.42] | [4.56, 7.11] | 6.71 [3.49, 10.5] | 4.24 [2.59, 6.18] | 6.56 [4.63, 8.70] |
|  | Huber − median | -0.69 [-1.06, -0.28] | [-1.00, -0.32] | -1.10 [-1.78, -0.44] | -0.33 [-1.06, 0.43] | -0.65 [-1.19, -0.12] |
|  | Dempster − median | 1.11 [-0.35, 2.63] | [-0.49, 3.01] | 0.65 [-1.61, 2.84] | 0.14 [-0.91, 1.04] | 2.52 [-1.02, 6.38] |
|  | Agree.-disc. − gate+med. | 6.28 [5.01, 7.62] | [5.02, 7.72] | 6.69 [4.07, 9.65] | 4.60 [3.27, 5.98] | 7.56 [5.55, 9.92] |
|  | Murphy − median | 1.10 [-0.38, 2.62] | [-0.51, 3.08] | 0.69 [-1.92, 2.99] | 0.08 [-0.97, 0.97] | 2.51 [-1.07, 6.38] |
|  | Deng − median | 1.07 [-0.41, 2.56] | [-0.52, 3.03] | 0.63 [-2.02, 2.94] | 0.08 [-0.97, 0.96] | 2.48 [-1.07, 6.29] |
|  | Agree.-disc.† − gate+med. | 5.00 [3.67, 6.51] | [3.59, 6.45] | 6.57 [3.39, 10.4] | 2.87 [1.94, 3.84] | 5.62 [3.70, 7.67] |
| maj_drift_5 | MoNIG − median | 0.03 [-0.48, 0.55] | [-0.49, 0.58] | -0.83 [-1.85, 0.10] | 0.60 [-0.21, 1.55] | 0.30 [-0.39, 1.02] |
|  | Median − gate+med. | 1.88 [1.41, 2.40] | [1.47, 2.32] | 1.97 [1.04, 3.07] | 1.44 [0.78, 2.22] | 2.25 [1.49, 3.13] |
|  | Huber − median | -0.47 [-0.68, -0.26] | [-0.67, -0.25] | -0.75 [-1.06, -0.45] | -0.38 [-0.78, 0.05] | -0.29 [-0.58, 0.00] |
|  | Dempster − median | 0.30 [-0.53, 1.16] | [-0.63, 1.42] | -0.24 [-1.56, 1.06] | 0.04 [-0.55, 0.56] | 1.07 [-0.86, 3.20] |
|  | Agree.-disc. − gate+med. | 2.01 [1.53, 2.50] | [1.45, 2.71] | 1.60 [1.03, 2.13] | 1.62 [1.02, 2.31] | 2.78 [1.66, 3.99] |
|  | Murphy − median | 0.32 [-0.50, 1.18] | [-0.63, 1.46] | -0.15 [-1.59, 1.18] | 0.05 [-0.54, 0.57] | 1.04 [-0.88, 3.16] |
|  | Deng − median | 0.30 [-0.51, 1.15] | [-0.64, 1.42] | -0.19 [-1.65, 1.14] | 0.05 [-0.54, 0.57] | 1.01 [-0.88, 3.10] |
|  | Agree.-disc.† − gate+med. | 1.38 [0.89, 1.88] | [0.86, 1.90] | 1.68 [0.73, 2.73] | 0.68 [0.27, 1.13] | 1.79 [0.84, 2.77] |

**Table S4.** SensEURCity: differences in mean excess RMSE (µg/m³) with 95 % intervals from window clusters (all cells), calendar-day clusters, and window clusters within each split direction

| Setting | Difference | Window clusters | Day clusters | D1 | D2 |
|---|---|---|---|---|---|
| step_10 | MoNIG − median | 1.22 [0.98, 1.46] | [0.96, 1.45] | 1.44 [1.14, 1.71] | 1.00 [0.62, 1.41] |
|  | Median − gate+med. | -0.01 [-0.05, 0.02] | [-0.05, 0.02] | -0.03 [-0.09, 0.02] | 0.01 [-0.02, 0.04] |
|  | Huber − median | 0.01 [-0.01, 0.03] | [0.00, 0.03] | 0.02 [0.00, 0.05] | 0.00 [-0.02, 0.03] |
|  | Dempster − median | 1.77 [1.23, 2.29] | [1.26, 2.19] | 2.12 [1.50, 2.78] | 1.42 [0.56, 2.24] |
|  | Agree.-disc. − gate+med. | 0.40 [0.19, 0.66] | [0.14, 0.72] | 0.74 [0.35, 1.16] | 0.07 [0.00, 0.14] |
|  | Murphy − median | 1.60 [1.14, 2.05] | [1.13, 1.98] | 2.03 [1.50, 2.57] | 1.17 [0.48, 1.89] |
|  | Deng − median | 1.58 [1.12, 2.02] | [1.11, 1.95] | 2.01 [1.49, 2.55] | 1.14 [0.46, 1.85] |
|  | Agree.-disc.† − gate+med. | -0.02 [-0.07, 0.02] | [-0.08, 0.02] | -0.05 [-0.14, 0.01] | 0.01 [-0.02, 0.05] |
| spikes_10 | MoNIG − median | 0.15 [0.12, 0.19] | [0.12, 0.18] | 0.18 [0.13, 0.22] | 0.13 [0.07, 0.18] |
|  | Median − gate+med. | 0.00 [0.00, 0.00] | [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
|  | Huber − median | 0.00 [0.00, 0.00] | [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
|  | Dempster − median | 0.25 [0.18, 0.32] | [0.19, 0.31] | 0.26 [0.18, 0.36] | 0.24 [0.13, 0.36] |
|  | Agree.-disc. − gate+med. | 0.05 [0.02, 0.10] | [0.01, 0.10] | 0.10 [0.04, 0.18] | 0.01 [0.00, 0.01] |
|  | Murphy − median | 0.23 [0.16, 0.30] | [0.17, 0.28] | 0.25 [0.18, 0.33] | 0.21 [0.10, 0.32] |
|  | Deng − median | 0.23 [0.16, 0.29] | [0.16, 0.28] | 0.25 [0.18, 0.33] | 0.20 [0.09, 0.31] |
|  | Agree.-disc.† − gate+med. | 0.00 [0.00, 0.00] | [0.00, 0.00] | 0.00 [-0.01, 0.00] | 0.00 [0.00, 0.00] |
| drift_10 | MoNIG − median | 0.52 [0.39, 0.65] | [0.39, 0.64] | 0.65 [0.46, 0.81] | 0.39 [0.22, 0.58] |
|  | Median − gate+med. | 0.00 [-0.01, 0.01] | [-0.01, 0.01] | -0.01 [-0.02, 0.00] | 0.01 [-0.01, 0.02] |
|  | Huber − median | 0.01 [-0.01, 0.02] | [0.00, 0.02] | 0.02 [-0.01, 0.04] | 0.00 [-0.02, 0.02] |
|  | Dempster − median | 0.65 [0.39, 0.91] | [0.39, 0.91] | 0.97 [0.63, 1.32] | 0.34 [0.02, 0.67] |
|  | Agree.-disc. − gate+med. | 0.23 [0.09, 0.41] | [0.07, 0.42] | 0.42 [0.15, 0.74] | 0.04 [0.01, 0.08] |
|  | Murphy − median | 0.63 [0.40, 0.85] | [0.39, 0.87] | 0.97 [0.66, 1.27] | 0.30 [0.05, 0.55] |
|  | Deng − median | 0.62 [0.40, 0.84] | [0.39, 0.86] | 0.96 [0.66, 1.26] | 0.29 [0.06, 0.54] |
|  | Agree.-disc.† − gate+med. | -0.01 [-0.02, 0.01] | [-0.03, 0.01] | -0.02 [-0.05, 0.00] | 0.01 [0.00, 0.03] |
| stuck_0 | MoNIG − median | 0.00 [-0.01, 0.02] | [-0.01, 0.02] | 0.01 [-0.01, 0.04] | 0.00 [-0.03, 0.02] |
|  | Median − gate+med. | 0.00 [-0.01, 0.00] | [-0.01, 0.00] | 0.00 [0.00, 0.00] | -0.01 [-0.02, 0.00] |
|  | Huber − median | 0.00 [0.00, 0.01] | [0.00, 0.01] | 0.00 [0.00, 0.01] | 0.00 [-0.01, 0.01] |
|  | Dempster − median | 0.00 [-0.02, 0.02] | [-0.03, 0.02] | -0.01 [-0.05, 0.03] | 0.01 [-0.01, 0.03] |
|  | Agree.-disc. − gate+med. | 0.00 [-0.01, 0.01] | [-0.01, 0.01] | 0.01 [0.00, 0.02] | -0.01 [-0.02, 0.00] |
|  | Murphy − median | 0.00 [-0.02, 0.03] | [-0.03, 0.03] | -0.01 [-0.05, 0.03] | 0.01 [-0.01, 0.05] |
|  | Deng − median | 0.00 [-0.02, 0.03] | [-0.03, 0.03] | -0.01 [-0.05, 0.03] | 0.01 [-0.01, 0.05] |
|  | Agree.-disc.† − gate+med. | 0.00 [-0.01, 0.00] | [-0.01, 0.00] | 0.00 [-0.01, 0.00] | -0.01 [-0.02, 0.00] |
| maj_step_5 | MoNIG − median | 1.29 [0.69, 1.96] | [0.69, 2.20] | 1.98 [1.03, 3.07] | 0.60 [-0.02, 1.20] |
|  | Median − gate+med. | 0.04 [-0.07, 0.17] | [-0.12, 0.17] | 0.00 [-0.01, 0.00] | 0.09 [-0.16, 0.34] |
|  | Huber − median | 0.29 [0.09, 0.50] | [0.09, 0.50] | 0.36 [0.03, 0.69] | 0.23 [0.01, 0.45] |
|  | Dempster − median | 1.19 [0.15, 2.27] | [0.15, 2.39] | 2.39 [0.86, 3.88] | 0.00 [-1.28, 1.36] |
|  | Agree.-disc. − gate+med. | 1.58 [0.55, 2.82] | [0.52, 2.89] | 2.75 [0.81, 4.97] | 0.41 [-0.04, 0.87] |
|  | Murphy − median | 1.22 [0.10, 2.39] | [0.14, 2.45] | 2.79 [1.10, 4.45] | -0.36 [-1.56, 0.83] |
|  | Deng − median | 1.19 [0.09, 2.35] | [0.12, 2.42] | 2.77 [1.10, 4.43] | -0.38 [-1.59, 0.81] |
|  | Agree.-disc.† − gate+med. | -0.02 [-0.16, 0.15] | [-0.22, 0.15] | -0.09 [-0.21, 0.01] | 0.05 [-0.24, 0.35] |
| maj_drift_5 | MoNIG − median | 0.23 [-0.12, 0.62] | [-0.10, 0.72] | 0.48 [-0.09, 1.11] | -0.01 [-0.38, 0.33] |
|  | Median − gate+med. | 0.00 [-0.05, 0.06] | [-0.06, 0.05] | 0.00 [0.00, 0.00] | 0.00 [-0.10, 0.11] |
|  | Huber − median | 0.13 [-0.03, 0.32] | [-0.03, 0.32] | 0.21 [-0.08, 0.54] | 0.05 [-0.10, 0.20] |
|  | Dempster − median | 0.17 [-0.48, 0.82] | [-0.46, 0.89] | 0.72 [-0.41, 1.71] | -0.38 [-1.09, 0.31] |
|  | Agree.-disc. − gate+med. | 1.00 [0.18, 2.01] | [0.14, 2.03] | 1.89 [0.34, 3.69] | 0.11 [-0.05, 0.27] |
|  | Murphy − median | 0.28 [-0.45, 1.03] | [-0.40, 1.04] | 0.95 [-0.32, 2.06] | -0.39 [-1.15, 0.34] |
|  | Deng − median | 0.27 [-0.47, 1.01] | [-0.41, 1.01] | 0.93 [-0.34, 2.01] | -0.40 [-1.14, 0.32] |
|  | Agree.-disc.† − gate+med. | -0.06 [-0.15, 0.02] | [-0.16, 0.02] | -0.10 [-0.20, -0.01] | -0.02 [-0.16, 0.11] |

**Table S5.** Evidence, MoNIG weight and gate coverage of the injected source(s) by setting: share of cells with falling evidence (single source: median log ratio over the window; majority: median over the injected sources of each source's median log ratio) and on altered rows (median over the cell's altered source-rows); the remaining columns as in the main text. Share of cells with falling evidence (window-bootstrap interval) and on altered rows; uniform weight n/K; median normalized MoNIG weight before and after injection; median absolute residual; share of cells where the weight rose; share where MoNIG's excess exceeded the mean's given that the weight rose or fell; gate rejection of injected rows for positive and negative faults (%)

| Network | Setting | ν down (%) | Altered rows (%) | n/K | w before | w after | \|resid.\| | w rose (%) | Worse \| rose (%) | Worse \| fell (%) | Gate + (%) | Gate − (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Building network | step_2 | 27.5 [24.9, 30.3] | 28 | 0.200 | 0.180 | 0.222 | 5.83 | 72 | 67 | 42 | 19 | 8 |
|  | step_5 | 14.5 [12.1, 16.8] | 14 | 0.200 | 0.180 | 0.316 | 9.48 | 86 | 78 | 25 | 78 | 60 |
|  | step_10 | 11.8 [10, 14.0] | 12 | 0.200 | 0.180 | 0.436 | 10.8 | 88 | 84 | 6 | 99 | 97 |
|  | spikes_10 | 0 [0, 0] | 11 | 0.200 | 0.180 | 0.180 | 0.80 | 69 | 85 | 42 | 8 | 7 |
|  | drift_10 | 14.6 [12.2, 17.0] | 15 | 0.200 | 0.180 | 0.319 | 8.42 | 86 | 81 | 19 | 64 | 54 |
|  | stuck_0 | 47.8 [42.6, 53.0] | 48 | 0.200 | 0.180 | 0.181 | 1.56 | 51 | 57 | 42 | 4 | 4 |
|  | maj_step_5 | 5 [2, 9] | 5 | 0.600 | 0.594 | 0.759 | 10.6 | 98 | 78 | 60 | 79 | 59 |
|  | maj_drift_5 | 16.0 [10, 23.0] | 15 | 0.600 | 0.594 | 0.682 | 6.57 | 92 | 73 | 50 | 35 | 24 |
| SensEURCity | step_2 | 54.5 [50.4, 58.5] | 54 | 0.071 | 0.020 | 0.013 | 6.16 | 46 | 50 | 51 | 4 | 4 |
|  | step_5 | 61.3 [58.0, 64.3] | 61 | 0.071 | 0.020 | 0.007 | 8.06 | 38 | 58 | 56 | 6 | 9 |
|  | step_10 | 71.4 [69.0, 73.7] | 71 | 0.071 | 0.020 | 0.001 | 13.2 | 29 | 67 | 51 | 71 | 62 |
|  | spikes_10 | 0 [0, 0] | 71 | 0.071 | 0.020 | 0.020 | 5.41 | 27 | 64 | 51 | 6 | 7 |
|  | drift_10 | 63.5 [60.7, 66.2] | 64 | 0.071 | 0.020 | 0.006 | 8.47 | 37 | 61 | 53 | 17 | 20 |
|  | stuck_0 | 48.0 [44.4, 51.9] | 48 | 0.071 | 0.020 | 0.021 | 5.10 | 53 | 53 | 56 | 3 | 4 |
|  | maj_step_5 | 77.1 [66.7, 87.5] | 81 | 0.571 | 0.601 | 0.640 | 9.21 | 54 | 44 | 52 | 5 | 7 |
|  | maj_drift_5 | 70.8 [59.4, 82.3] | 65 | 0.571 | 0.601 | 0.617 | 6.83 | 53 | 47 | 44 | 4 | 4 |

**Table S6.** Gate on uninjected rows: share of rows with at least one source rejected, share of source readings rejected, and gate threshold (validation maximum \|z\|, 99.9 % quantile; median and quartiles over runs and sources)

| Network | Rows (%) | Readings (%) | Threshold |
|---|---|---|---|
| Building network | 9.8 | 2.55 | 3.7 [3.0, 5.0] |
| SensEURCity | 13.1 | 3.50 | 9.0 [7.9, 10.1] |

**Table S7.** Absolute accuracy of every rule (belief-function rules on the corrected frame) under six fault settings (single-source faults with m = 10, stuck values, five-SD majority faults): mean faulty RMSE, mean 95th percentile and largest absolute error, valid outputs, rows within τ, and mean longest run of consecutive rows with error above τ (not of invalid outputs)

| Network | Setting | Rule | Faulty RMSE | p95 | Max | Valid (%) | Within τ (%) | Longest run |
|---|---|---|---|---|---|---|---|---|
| Building network | step_10 | MoNIG | 10.1 | 11.7 | 83.1 | 100.0 | 39.4 | 34.0 |
|  |  | Mean | 5.52 | 6.73 | 42.2 | 100.0 | 45.9 | 30.3 |
|  |  | Median | 1.45 | 2.32 | 33.9 | 100.0 | 86.8 | 5.7 |
|  |  | Huber | 1.61 | 2.58 | 30.2 | 100.0 | 85.1 | 6.3 |
|  |  | Gate + median | 1.28 | 2.03 | 12.9 | 99.9 | 88.7 | 4.7 |
|  |  | B–I | 1.39 | 2.24 | 38.9 | 100.0 | 88.5 | 4.8 |
|  |  | Dempster | 12.0 | 14.7 | 154 | 100.0 | 41.5 | 32.3 |
|  |  | Murphy | 10.6 | 13.5 | 145 | 100.0 | 45.6 | 29.5 |
|  |  | Deng | 10.3 | 13.2 | 142 | 100.0 | 46.0 | 29.3 |
|  |  | Agree. disc. | 5.43 | 7.87 | 53.3 | 100.0 | 56.4 | 21.0 |
|  |  | Agree. disc.† | 1.94 | 3.16 | 82.3 | 100.0 | 83.2 | 7.0 |
|  | spikes_10 | MoNIG | 3.16 | 5.90 | 66.8 | 100.0 | 82.3 | 6.0 |
|  |  | Mean | 2.26 | 4.06 | 39.4 | 100.0 | 83.0 | 5.6 |
|  |  | Median | 1.30 | 2.00 | 30.9 | 100.0 | 88.8 | 4.8 |
|  |  | Huber | 1.33 | 2.06 | 26.1 | 100.0 | 88.7 | 4.8 |
|  |  | Gate + median | 1.27 | 1.97 | 10.4 | 100.0 | 89.0 | 4.7 |
|  |  | B–I | 1.22 | 1.94 | 17.4 | 100.0 | 89.4 | 4.6 |
|  |  | Dempster | 3.38 | 6.00 | 142 | 100.0 | 85.1 | 5.4 |
|  |  | Murphy | 3.04 | 5.30 | 123 | 100.0 | 85.5 | 5.3 |
|  |  | Deng | 2.97 | 5.16 | 116 | 100.0 | 85.6 | 5.3 |
|  |  | Agree. disc. | 2.01 | 3.46 | 49.7 | 100.0 | 86.7 | 4.8 |
|  |  | Agree. disc.† | 1.41 | 2.23 | 73.7 | 100.0 | 87.9 | 4.9 |
|  | drift_10 | MoNIG | 6.01 | 10.3 | 81.9 | 100.0 | 52.7 | 25.5 |
|  |  | Mean | 3.80 | 6.12 | 36.5 | 100.0 | 60.7 | 20.9 |
|  |  | Median | 1.39 | 2.19 | 26.1 | 100.0 | 87.5 | 5.4 |
|  |  | Huber | 1.50 | 2.42 | 23.3 | 100.0 | 86.3 | 5.9 |
|  |  | Gate + median | 1.31 | 2.09 | 13.5 | 100.0 | 88.2 | 5.1 |
|  |  | B–I | 1.47 | 2.47 | 34.0 | 100.0 | 88.5 | 4.9 |
|  |  | Dempster | 7.19 | 12.7 | 143 | 100.0 | 52.6 | 24.9 |
|  |  | Murphy | 6.35 | 11.2 | 122 | 100.0 | 55.4 | 23.2 |
|  |  | Deng | 6.19 | 10.9 | 114 | 100.0 | 55.6 | 23.1 |
|  |  | Agree. disc. | 3.55 | 6.22 | 51.2 | 100.0 | 67.0 | 15.4 |
|  |  | Agree. disc.† | 1.72 | 2.79 | 68.6 | 100.0 | 85.1 | 6.3 |
|  | stuck_0 | MoNIG | 1.75 | 2.87 | 31.7 | 100.0 | 83.4 | 6.4 |
|  |  | Mean | 1.75 | 2.81 | 27.9 | 100.0 | 84.6 | 5.5 |
|  |  | Median | 1.27 | 1.96 | 13.2 | 100.0 | 89.2 | 4.5 |
|  |  | Huber | 1.30 | 2.01 | 16.9 | 100.0 | 89.0 | 4.5 |
|  |  | Gate + median | 1.26 | 1.99 | 13.2 | 100.0 | 89.3 | 4.6 |
|  |  | B–I | 1.28 | 2.01 | 17.4 | 100.0 | 88.7 | 4.7 |
|  |  | Dempster | 1.61 | 2.63 | 41.8 | 100.0 | 84.6 | 6.4 |
|  |  | Murphy | 1.53 | 2.48 | 32.3 | 100.0 | 84.7 | 6.4 |
|  |  | Deng | 1.52 | 2.46 | 31.8 | 100.0 | 84.8 | 6.4 |
|  |  | Agree. disc. | 1.47 | 2.44 | 44.4 | 100.0 | 87.3 | 4.9 |
|  |  | Agree. disc.† | 1.33 | 2.07 | 15.1 | 100.0 | 88.1 | 4.8 |
|  | maj_step_5 | MoNIG | 10.7 | 12.3 | 50.2 | 100.0 | 12.7 | 51.2 |
|  |  | Mean | 8.95 | 10.3 | 46.7 | 100.0 | 13.0 | 50.8 |
|  |  | Median | 9.33 | 10.8 | 36.5 | 100.0 | 19.0 | 46.5 |
|  |  | Huber | 8.66 | 10.1 | 34.6 | 100.0 | 14.8 | 48.8 |
|  |  | Gate + median | 3.49 | 5.09 | 30.2 | 99.8 | 66.4 | 16.2 |
|  |  | B–I | 7.48 | 9.67 | 38.8 | 100.0 | 33.9 | 34.7 |
|  |  | Dempster | 10.6 | 13.3 | 83.1 | 100.0 | 26.6 | 40.7 |
|  |  | Murphy | 10.5 | 13.2 | 82.2 | 100.0 | 27.1 | 40.7 |
|  |  | Deng | 10.5 | 13.1 | 81.5 | 100.0 | 26.7 | 40.8 |
|  |  | Agree. disc. | 9.90 | 12.1 | 64.6 | 99.8 | 12.5 | 50.8 |
|  |  | Agree. disc.† | 8.54 | 10.2 | 67.1 | 99.8 | 21.8 | 44.3 |
|  | maj_drift_5 | MoNIG | 6.67 | 10.8 | 42.7 | 100.0 | 34.5 | 37.0 |
|  |  | Mean | 5.86 | 9.13 | 40.2 | 100.0 | 35.5 | 36.1 |
|  |  | Median | 6.24 | 9.98 | 35.2 | 100.0 | 37.5 | 34.1 |
|  |  | Huber | 5.79 | 9.14 | 31.1 | 100.0 | 37.4 | 34.5 |
|  |  | Gate + median | 4.34 | 7.29 | 30.0 | 100.0 | 55.0 | 23.6 |
|  |  | B–I | 5.48 | 8.94 | 31.4 | 100.0 | 44.9 | 27.9 |
|  |  | Dempster | 6.72 | 11.1 | 71.2 | 100.0 | 42.9 | 30.9 |
|  |  | Murphy | 6.66 | 10.9 | 71.4 | 100.0 | 43.4 | 30.9 |
|  |  | Deng | 6.62 | 10.9 | 70.8 | 100.0 | 43.2 | 30.9 |
|  |  | Agree. disc. | 6.47 | 10.3 | 62.5 | 99.9 | 33.7 | 36.9 |
|  |  | Agree. disc.† | 5.77 | 9.27 | 66.4 | 99.9 | 40.3 | 32.2 |
| SensEURCity | step_10 | MoNIG | 7.91 | 12.1 | 71.9 | 100.0 | 73.3 | 21.2 |
|  |  | Mean | 6.67 | 10.1 | 53.2 | 100.0 | 77.4 | 18.5 |
|  |  | Median | 6.17 | 9.66 | 53.1 | 100.0 | 80.8 | 14.7 |
|  |  | Huber | 6.26 | 9.65 | 52.9 | 100.0 | 80.2 | 15.4 |
|  |  | Gate + median | 6.19 | 9.72 | 53.1 | 98.4 | 80.7 | 14.4 |
|  |  | B–I | 6.37 | 9.83 | 53.5 | 100.0 | 79.6 | 15.4 |
|  |  | Dempster | 8.47 | 13.1 | 166 | 100.0 | 74.4 | 20.1 |
|  |  | Murphy | 8.36 | 13.1 | 166 | 100.0 | 75.0 | 19.2 |
|  |  | Deng | 8.32 | 13.0 | 166 | 100.0 | 75.1 | 19.1 |
|  |  | Agree. disc. | 6.61 | 10.4 | 69.1 | 100.0 | 79.5 | 15.0 |
|  |  | Agree. disc.† | 6.21 | 9.76 | 53.1 | 100.0 | 80.6 | 14.3 |
|  | spikes_10 | MoNIG | 6.82 | 10.9 | 60.5 | 100.0 | 78.0 | 15.7 |
|  |  | Mean | 6.32 | 9.76 | 52.3 | 100.0 | 79.4 | 15.7 |
|  |  | Median | 6.14 | 9.63 | 52.7 | 100.0 | 81.1 | 14.5 |
|  |  | Huber | 6.22 | 9.57 | 52.1 | 100.0 | 80.4 | 15.2 |
|  |  | Gate + median | 6.15 | 9.66 | 52.7 | 98.5 | 80.9 | 14.4 |
|  |  | B–I | 6.38 | 9.79 | 52.5 | 100.0 | 79.2 | 15.4 |
|  |  | Dempster | 6.92 | 11.3 | 117 | 100.0 | 79.9 | 13.6 |
|  |  | Murphy | 6.95 | 11.5 | 118 | 100.0 | 79.7 | 14.0 |
|  |  | Deng | 6.94 | 11.5 | 118 | 100.0 | 79.7 | 14.0 |
|  |  | Agree. disc. | 6.21 | 9.81 | 60.7 | 100.0 | 80.8 | 14.3 |
|  |  | Agree. disc.† | 6.19 | 9.73 | 52.9 | 100.0 | 80.9 | 14.1 |
|  | drift_10 | MoNIG | 7.21 | 11.6 | 62.9 | 100.0 | 76.5 | 18.2 |
|  |  | Mean | 6.46 | 9.94 | 52.4 | 100.0 | 78.9 | 17.0 |
|  |  | Median | 6.16 | 9.68 | 52.7 | 100.0 | 80.9 | 14.7 |
|  |  | Huber | 6.25 | 9.64 | 52.1 | 100.0 | 80.4 | 15.3 |
|  |  | Gate + median | 6.17 | 9.72 | 52.7 | 98.4 | 80.8 | 14.5 |
|  |  | B–I | 6.41 | 9.88 | 52.6 | 100.0 | 79.4 | 15.6 |
|  |  | Dempster | 7.35 | 12.2 | 91.1 | 100.0 | 78.6 | 16.3 |
|  |  | Murphy | 7.38 | 12.4 | 98.9 | 100.0 | 78.5 | 15.9 |
|  |  | Deng | 7.36 | 12.3 | 98.9 | 100.0 | 78.6 | 15.9 |
|  |  | Agree. disc. | 6.42 | 10.1 | 63.1 | 100.0 | 80.2 | 14.9 |
|  |  | Agree. disc.† | 6.21 | 9.78 | 52.9 | 100.0 | 80.8 | 14.3 |
|  | stuck_0 | MoNIG | 6.67 | 10.5 | 55.4 | 100.0 | 78.4 | 16.1 |
|  |  | Mean | 6.29 | 9.63 | 52.4 | 100.0 | 79.6 | 16.2 |
|  |  | Median | 6.14 | 9.60 | 52.7 | 100.0 | 81.0 | 14.7 |
|  |  | Huber | 6.22 | 9.54 | 52.1 | 100.0 | 80.4 | 15.5 |
|  |  | Gate + median | 6.15 | 9.64 | 52.7 | 98.5 | 80.9 | 14.5 |
|  |  | B–I | 6.38 | 9.76 | 52.6 | 100.0 | 79.1 | 15.9 |
|  |  | Dempster | 6.67 | 10.7 | 59.7 | 100.0 | 80.2 | 14.7 |
|  |  | Murphy | 6.72 | 11.0 | 60.1 | 100.0 | 80.0 | 14.5 |
|  |  | Deng | 6.71 | 11.0 | 60.1 | 100.0 | 80.0 | 14.5 |
|  |  | Agree. disc. | 6.16 | 9.67 | 53.5 | 100.0 | 80.9 | 14.5 |
|  |  | Agree. disc.† | 6.19 | 9.70 | 52.9 | 100.0 | 80.9 | 14.3 |
|  | maj_step_5 | MoNIG | 9.22 | 13.7 | 52.5 | 100.0 | 67.6 | 27.3 |
|  |  | Mean | 8.71 | 12.3 | 50.9 | 100.0 | 65.4 | 34.1 |
|  |  | Median | 7.41 | 11.1 | 50.2 | 100.0 | 72.5 | 23.7 |
|  |  | Huber | 7.78 | 11.4 | 50.9 | 100.0 | 70.6 | 26.4 |
|  |  | Gate + median | 7.38 | 11.1 | 50.2 | 97.0 | 73.7 | 22.1 |
|  |  | B–I | 7.59 | 11.3 | 50.9 | 100.0 | 72.9 | 23.1 |
|  |  | Dempster | 9.13 | 13.8 | 55.6 | 100.0 | 71.3 | 19.6 |
|  |  | Murphy | 9.21 | 14.3 | 56.9 | 100.0 | 72.5 | 19.2 |
|  |  | Deng | 9.17 | 14.3 | 56.7 | 100.0 | 72.6 | 19.0 |
|  |  | Agree. disc. | 8.97 | 13.1 | 50.1 | 100.0 | 66.4 | 28.5 |
|  |  | Agree. disc.† | 7.39 | 11.1 | 50.2 | 100.0 | 72.4 | 23.2 |
|  | maj_drift_5 | MoNIG | 7.96 | 12.7 | 52.1 | 100.0 | 74.2 | 22.2 |
|  |  | Mean | 7.89 | 11.7 | 52.1 | 100.0 | 71.4 | 26.1 |
|  |  | Median | 7.20 | 11.1 | 53.1 | 100.0 | 75.9 | 19.2 |
|  |  | Huber | 7.40 | 11.2 | 52.2 | 100.0 | 74.2 | 22.7 |
|  |  | Gate + median | 7.21 | 11.1 | 53.1 | 97.6 | 75.9 | 19.2 |
|  |  | B–I | 7.47 | 11.2 | 52.1 | 100.0 | 74.1 | 22.2 |
|  |  | Dempster | 7.89 | 12.9 | 56.4 | 100.0 | 77.4 | 17.7 |
|  |  | Murphy | 8.06 | 13.5 | 58.5 | 100.0 | 76.7 | 17.5 |
|  |  | Deng | 8.03 | 13.5 | 58.5 | 100.0 | 76.7 | 17.5 |
|  |  | Agree. disc. | 8.21 | 12.8 | 57.4 | 100.0 | 72.1 | 22.2 |
|  |  | Agree. disc.† | 7.18 | 11.1 | 53.3 | 100.0 | 75.8 | 19.2 |

**Table S8.** Discretization diagnostics of the pre-registered frame (Dempster's rule on self-reported-variance masses): total (not excess) RMSE by number of bins and with a recentred frame, closed form, median; share of cells within 5 % of the 4,096-bin RMSE; rows within tolerance of the closed form; rows whose largest bin holds more than 0.999 of the mass; rows where the discounted singleton mass vanished (fallback to the median)

| System, rows | Cells | 256 | 4,096 | 256 rec. | 4,096 rec. | Closed | Median | ≤ 5 % (%) | ≤ tol. (%) | Max bin (%) | Fallback |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Intel, base | 213 | 7.67 | 1.70 | 5.31 | 1.63 | 1.46 | 1.28 | 77 | 85 | 2.2 | 0 |
| Intel, maj_step_5 | 213 | 26.3 | 10.6 | 20.9 | 10.7 | 10.6 | 9.33 | 59 | 37 | 21.8 | 0 |
| Intel, step_10 | 1065 | 152 | 19.9 | 33.6 | 13.1 | 12.0 | 1.45 | 63 | 43 | 21.4 | 0 |
| SensEURCity, base | 96 | 38.9 | 7.90 | 39.3 | 8.15 | 6.67 | 6.14 | 60 | 61 | 48.2 | 0 |
| SensEURCity, maj_step_5 | 96 | 48.0 | 10.0 | 51.6 | 10.3 | 9.13 | 7.41 | 49 | 41 | 67.0 | 0 |
| SensEURCity, step_10 | 1344 | 79.5 | 11.6 | 80.1 | 12.1 | 8.47 | 6.17 | 55 | 51 | 60.2 | 0 |

**Table S9.** The ten cells with the largest 256-bin error relative to the closed form: largest self-reported predictive SD in the window and RMSE of Dempster's rule with 256 and 4,096 bins, of the closed form and of the median

| System | Run | Window | Setting | Injected | Largest SD | 256 | 4,096 | Closed | Median |
|---|---|---|---|---|---|---|---|---|---|
| Intel | 45_o0_s0 | 45_o0_w1 | step_10 | 0 | 2,772,244 | 36,808 | 2,250 | 2.60 | 5.12 |
| Intel | 45_o0_s0 | 45_o0_w2 | step_10 | 0 | 2,319,383 | 32,958 | 2,008 | 0.40 | 1.25 |
| Intel | 45_o0_s0 | 45_o0_w7 | step_10 | 0 | 2,586,443 | 27,335 | 1,661 | 0.69 | 1.85 |
| Intel | 45_o0_s0 | 45_o0_w3 | step_10 | 0 | 2,748,295 | 19,392 | 1,165 | 0.38 | 1.74 |
| SensEURCity | D1_s0 | D1_w7 | step_10 | 9 | 2,127,493 | 10,405 | 645 | 21.7 | 12.6 |
| SensEURCity | D1_s0 | D1_w4 | step_10 | 9 | 3,089,525 | 9,687 | 598 | 7.11 | 5.17 |
| SensEURCity | D1_s0 | D1_w12 | step_10 | 12 | 4,129,489 | 8,310 | 511 | 19.0 | 15.7 |
| Intel | 45_o0_s2 | 45_o0_w2 | step_10 | 3 | 452,112 | 5,348 | 310 | 0.80 | 0.49 |
| Intel | 45_o0_s0 | 45_o0_w0 | step_10 | 0 | 336,294 | 4,835 | 252 | 0.08 | 0.20 |
| SensEURCity | D2_s1 | D2_w14 | step_10 | 0 | 604,753 | 4,375 | 189 | 6.46 | 5.86 |

Validation of the corrected frame (Amendment 5). Building network: 99th percentile of \|Dempster − closed form\| over rows at most 0.0037 (tolerance 0.064; largest deviation 0.206); share of the 605 re-checked cells whose RMSE changed by at most 5 % with a four-times finer frame: Dempster's rule 100 %, Murphy's rule 100 %, Deng et al.'s rule 97 %, agreement discounting (test-row scale) 41 %, agreement discounting (validation scale) 60 %, fixed-SD Dempster 100 %, fixed-SD Murphy 100 %, fixed-SD Deng 95 %, fixed-SD agreement discounting (test-row scale) 68 %, fixed-SD agreement discounting (validation scale) 73 %, static-reliability discounting 91 %, common-SD agreement discounting (validation scale) 81 %; largest number of bins 131,072, rows at the cap 242. SensEURCity: 99th percentile of \|Dempster − closed form\| over rows at most 0.0011 (tolerance 0.307; largest deviation 0.033); share of the 798 re-checked cells whose RMSE changed by at most 5 % with a four-times finer frame: Dempster's rule 100 %, Murphy's rule 100 %, Deng et al.'s rule 100 %, agreement discounting (test-row scale) 95 %, agreement discounting (validation scale) 99 %, fixed-SD Dempster 100 %, fixed-SD Murphy 100 %, fixed-SD Deng 100 %, fixed-SD agreement discounting (test-row scale) 100 %, fixed-SD agreement discounting (validation scale) 100 %, static-reliability discounting 79 %, common-SD agreement discounting (validation scale) 100 %; largest number of bins 131,072, rows at the cap 3128.

**Table S10.** SensEURCity, seed 0 of each direction (the only checkpoints with end-to-end models): excess RMSE (µg/m³) of post hoc MoNIG and paired difference of each learned fusion and of the median from it on matched splits, windows and cells, each method with its own saved model, with 95 % window-bootstrap intervals; clean RMSE 6.59 for post hoc MoNIG and 7.39 for MoNIG with the published objective

| Setting | Cells | MoNIG post hoc | MoNIG, published objective | RELIABLE-BA clean | RELIABLE-BA all | RELIABLE-BA train rows | Median |
|---|---|---|---|---|---|---|---|
| step_2 | 448 | 0.04 | -0.05 [-0.13, 0.02] | 0.13 [0.00, 0.29] | 0.10 [-0.01, 0.22] | 0.15 [0.00, 0.34] | -0.03 [-0.09, 0.03] |
| step_5 | 448 | 0.26 | -0.21 [-0.37, -0.06] | 0.22 [-0.13, 0.64] | 0.16 [-0.14, 0.50] | 0.30 [-0.10, 0.81] | -0.24 [-0.39, -0.10] |
| step_10 | 448 | 1.25 | -1.00 [-1.39, -0.60] | 0.59 [-0.05, 1.21] | 0.55 [-0.05, 1.13] | 0.46 [-0.03, 1.03] | -1.19 [-1.56, -0.82] |
| spikes_10 | 448 | 0.15 | -0.10 [-0.16, -0.04] | 0.11 [0.00, 0.23] | 0.09 [-0.01, 0.19] | 0.10 [-0.02, 0.24] | -0.14 [-0.20, -0.09] |
| drift_10 | 448 | 0.48 | -0.37 [-0.56, -0.18] | 0.26 [-0.10, 0.64] | 0.21 [-0.10, 0.53] | 0.27 [-0.08, 0.73] | -0.44 [-0.62, -0.27] |
| stuck_0 | 448 | 0.03 | -0.03 [-0.08, 0.01] | -0.02 [-0.06, 0.01] | -0.02 [-0.06, 0.02] | -0.02 [-0.05, 0.00] | -0.02 [-0.06, 0.00] |
| maj_step_5 | 32 | 1.68 | -0.40 [-2.18, 1.37] | 5.10 [0.50, 11.0] | 3.78 [0.05, 8.43] | 5.40 [0.47, 11.7] | -0.70 [-1.96, 0.38] |
| maj_drift_5 | 32 | 1.05 | -0.34 [-1.42, 0.73] | 3.02 [0.40, 6.39] | 2.25 [0.09, 4.86] | 3.36 [0.44, 7.06] | -0.06 [-0.92, 0.69] |
