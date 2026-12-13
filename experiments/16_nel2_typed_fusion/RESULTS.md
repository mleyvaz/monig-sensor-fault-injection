# Experiment 16 — Results

Generated from `results/nel2_typed_fusion/summary.json` (`analyze.py`). Preregistration committed before the run (git 552bc7f).

## Preregistered hypotheses (seeds supporting, of 5; supported if >= 4)

| Hypothesis | Synthetic | Intel Lab |
|---|---|---|
| H1 | 4 (supported) | 1 (not supported) |
| H2 | 1 (not supported) | 0 (not supported) |
| H3 | 5 (supported) | 1 (not supported) |
| H4 | 0 (not supported) | 0 (not supported) |
| H5 | 0 (not supported) | 0 (not supported) |

**The preregistered typed fusion rule (TEF) is not supported on real data.** It improves on MoNIG under synthetic conflict (H1, H3) but fails H2, H4, H5 on synthetic data and H1-H5 on Intel Lab.

## Mean RMSE by regime


**synthetic**

| Method | clean | noise | conflict | ignorance | all |
|---|---|---|---|---|---|
| MoNIG | 0.164 | 0.808 | 0.448 | 1.113 | 0.730 |
| mean | 0.164 | 0.808 | 0.588 | 1.297 | 0.825 |
| wmean | 0.164 | 0.808 | 0.486 | 1.242 | 0.786 |
| median | 0.166 | 0.808 | 0.196 | 1.273 | 0.768 |
| wmedian | 0.167 | 0.808 | 0.316 | 1.279 | 0.788 |
| DL_random_effects | 0.163 | 0.808 | 0.528 | 1.260 | 0.800 |
| TEF | 0.165 | 0.808 | 0.316 | 1.219 | 0.763 |
| TEF_c1 | 0.164 | 0.808 | 0.317 | 1.242 | 0.771 |

**intel**

| Method | clean | fault | majority_faulty | all |
|---|---|---|---|---|
| MoNIG | 2.020 | 62.888 | 116.787 | 47.828 |
| mean | 1.810 | 28.920 | 87.603 | 27.709 |
| wmean | 2.273 | 79.318 | 130.014 | 58.459 |
| median | 1.588 | 2.083 | 104.762 | 25.601 |
| wmedian | 2.341 | 82.382 | 131.460 | 60.170 |
| DL_random_effects | 1.746 | 22.013 | 77.876 | 23.356 |
| TEF | 2.337 | 82.382 | 131.460 | 60.170 |
| TEF_c1 | 2.309 | 82.374 | 131.460 | 60.165 |

**airquality (test period, drift)**

| Method | RMSE | coverage90 |
|---|---|---|
| MoNIG | 0.634 | 0.54 |
| mean | 0.627 | 0.56 |
| wmean | 0.638 | 0.69 |
| median | 0.577 | 0.72 |
| wmedian | 0.718 | 0.76 |
| DL_random_effects | 0.599 | 0.79 |
| TEF | 0.688 | 0.70 |
| TEF_c1 | 0.716 | 0.58 |

## Diagnosis (post hoc, stated as such)

- Every method that weights sources by their own reported confidence (MoNIG's nu, precision-weighted mean, weighted median, TEF) is badly hurt by faulty sources, because faulty sensors produce extreme inputs on which the evidential networks extrapolate with high confidence. On Intel Lab fault rows: MoNIG 62.9, precision-weighted mean 79.3, TEF 82.4, unweighted mean 28.9, unweighted median 2.08 (deg C).
- The unweighted median is the best location on all three datasets except the synthetic out-of-distribution regime.
- MoNIG's aleatoric inflates x724-3976 on Intel fault rows (typed aleatoric x2.2-56.2); the calibration scale c collapses to ~0 on Intel (clean validation disagreement tiny relative to the networks' epistemic variances).
- Consequence: the location rule must not use the sources' own confidence once conflict is present. This proposal (typed consensus fusion) is tested prospectively in experiment 17 on new Intel Lab targets, preregistered before running.
