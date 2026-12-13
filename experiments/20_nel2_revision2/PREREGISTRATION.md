# Experiment 20 — Second revision study for NEL-2 (preregistration)

Written and committed to git on 2026-09-25, BEFORE this experiment is run. CPU only, no API calls.
Responds to the second referee report (papers/NEL2_fusion_conflict_noise/revision/referee_inffus_v2.md).
The preregistration is a git commit, not an independent registry.

## What is already known (not confirmatory here)
Experiment 19 (same data, same model families) found: on Intel real faults the input gate + MoNIG
beats TCF on fault rows; on injected benchmark faults TCF is best or near best; the distance to the
median identifies faulty sources far better than MoNIG trust; conformal intervals are calibrated only
without temporal shift; the calibrated flag is not reliable. Experiment 19's CT-slice results were
affected by a preprocessing bug (division by ~1e-9 for features constant in the training split).

## Changes relative to experiment 19
1. Preprocessing: features whose training standard deviation is < 1e-6 get sd = 1 (all datasets).
2. New methods: **gate + median** (unweighted median over the sources kept by the input gate; all kept if
   none pass); **Gaussian mean** and **Gaussian median** (unweighted mean / median of the same Gaussian
   heteroscedastic networks used by Gaussian IVW).
3. New regimes: benchmarks assign each test row to 0, 1, 2 or 3 faulty sources of 5 (probability 1/4
   each; 3 = majority faulty). Intel keeps its real regimes and adds **in-range faults**: rows with 1-2
   faulty sources whose faulty readings all have temperature within 5-50 C (faulty by battery voltage
   only), which an input range gate cannot see.
4. Intel rolling origins: (train days 0-6, validate 7-8, test >= 9), (0-9, 10-11, >= 12), (0-12, 13-14,
   >= 15); three seeds per origin (0, 1, 2). Benchmarks: five seeds.
5. Faulty-source identification scores (rows with >= 1 faulty source; AUROC over row-source pairs):
   distance to the median |gamma_k - median| (TCF); share of MoNIG disagreement nu_k (gamma_k - gamma)^2;
   distance to the Huber location |gamma_k - huber| / MAD scale; input-gate score (max abs standardised
   feature of source k); Gaussian reported variance of source k; low MoNIG trust -nu_k/nu.
6. Evidence ratios: median nu_k and median Gaussian variance of faulty over healthy sources on fault rows.
7. Paired bootstrap (1,000 resamples of test rows; day blocks for Intel) of fault-row RMSE(TCF) minus
   RMSE(best alternative), per seed.
8. Attribution study (synthetic, five seeds): the 2x2 design {low, high noise} x {no conflict, conflict},
   500 test rows per cell, f(x) = sin 3x + 0.3x, noise sd 0.15 for x < 0.8 and 0.8 for x >= 0.8, K = 5
   DER sources on noisy copies of x; "low noise" x ~ U(-2, 0.6), "high noise" x ~ U(1, 2); "conflict":
   sources 4 and 5 receive x + 1.2. A multinomial logistic regression is fitted on a validation copy of
   the same design (separate draw) to predict the 4 cells from (a) the fused MoNIG output (log aleatoric,
   log epistemic) and (b) the typed report (log TCF aleatoric, log TCF epistemic, log(1 + Q)).

## Hypotheses (benchmarks: 6 cells = 2 datasets x 3 fault types; Intel: 3 targets x 3 origins = 9 cells;
## a cell uses the median over its seeds)
- G1 (composition): on fault rows (1-2 faulty), RMSE(gate + median) <= min(RMSE(gate + MoNIG), RMSE(TCF))
  x 1.05 in >= 12 of the 15 cells.
- G2 (in-range real faults): on Intel in-range fault rows, RMSE(TCF) < RMSE(gate + MoNIG) in >= 6 of 9
  Intel cells (cells with fewer than 30 in-range fault rows are excluded and counted).
- G3 (fair identification): AUROC(distance to the median) >= max(AUROC of the other five scores) - 0.02
  in >= 10 of 15 cells.
- G4 (generality of the confidence failure): RMSE(Gaussian IVW) >= 1.5 x RMSE(Gaussian median) on fault
  rows in >= 10 of 15 cells.
- G5 (attribution): 4-cell balanced accuracy of the typed report exceeds that of the fused MoNIG output
  by >= 0.15 in >= 4 of 5 seeds.
Descriptive (all reported): clean, fault, majority-faulty and all-row RMSE for every method; coverage,
width and interval score of normalised split-conformal 90% intervals; flag rates (threshold = 99% quantile
of Q on clean validation); selective RMSE at 80% coverage (TCF Q vs MoNIG variance vs Gaussian IVW
variance); the paired bootstrap intervals; Study-3 claims D1-D4 recomputed on the gross-fault cells with
the fixed preprocessing.

## Contingencies
All results are reported, including those against the hypotheses. If the run is killed, completed
cells are kept (results are written per cell) and the remaining cells are rerun with the same seeds.
