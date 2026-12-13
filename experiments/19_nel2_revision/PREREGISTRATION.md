# Experiment 19 — Revision study for NEL-2: strong baselines, realistic faults, calibrated intervals, and a job for the typed report (preregistration)

Written and committed to git on 2026-09-25, BEFORE this experiment is run. CPU only, no API calls.
Responds to two adversarial reviews (papers/NEL2_fusion_conflict_noise/revision/). The preregistration
is a git commit, not an independent registry (a limitation stated in the paper).

## Disclosure of prior analyses on the same data
Experiments 09-11 (24 Sep 2026) analysed synthetic data, UCI Air Quality and Intel Lab mote 48 with
the same sources and splits as experiment 16 and already found that the unweighted median beats
MoNIG under faults. Experiments 17 (three other Intel targets) and 18 (superconductivity, CT slices)
were the first confirmatory tests on data not previously analysed. This experiment reuses the data
of experiments 17 and 18 (so it is not a fresh confirmation of TCF's accuracy) but tests new claims:
performance against strong baselines, in-distribution faults, calibrated intervals, calibrated
conflict flags, faulty-source identification and the generality of the confidence-weighting failure.

## Data and faults
- Intel Lab: the three targets of experiment 17 (real faults), same splits.
- Superconductivity and CT slices: as experiment 18, with three fault types applied to one or two
  of the five sources (each test row: clean / 1 faulty / 2 faulty, probability 1/3 each), on the same
  trained models: **gross** (+4 shift and N(0,1) noise on the standardised features, as exp. 18),
  **subtle** (+1 shift and N(0, 0.5^2) noise), **swap** (the source's features replaced by those of
  another randomly chosen test row: in-distribution, undetectable by input-range checks).
This gives 9 cells: 3 Intel targets + 2 benchmarks x 3 fault types. Five seeds per cell.

## Methods
- Per-source deep evidential regression (DER, as before) fused by: MoNIG (post hoc operator); TCF
  (unweighted median + typed report); unweighted mean; trimmed mean (drop min and max); Huber
  M-estimate of location (k = 1.345, MAD scale); DerSimonian-Laird random effects; **input gate +
  MoNIG** (a source is dropped if the maximum absolute standardised feature exceeds the 99.9%
  quantile of that statistic on clean validation data; if all are dropped, all are kept).
- **MoNIG end-to-end**: the five DER heads trained jointly with the loss of MoNIG (sum of per-source
  evidential losses plus the evidential loss of the fused NIG).
- **Gaussian heteroscedastic networks** (mean and log-variance, Gaussian NLL, same architecture) fused
  by inverse-variance weighting (generality of the confidence-weighting failure beyond DER).
- Intervals: normalised split-conformal calibration on the clean validation split (target 90%), applied
  identically to MoNIG (variance ale + epi), TCF (ale + epi), gate + MoNIG, Gaussian-IVW, and
  unnormalised (absolute residual) to the methods without a variance (mean, trimmed mean, Huber).
- Conflict flag: Cochran's Q with threshold = 99% quantile of Q on clean validation (calibrated).
- Faulty-source identification (rows with >= 1 faulty source): score of source k = |gamma_k - median_j
  gamma_j| (TCF residual) vs. MoNIG trust nu_k / sum nu (a source is predicted faulty when its trust
  is LOW, i.e. score = -trust); AUROC over (row, source) pairs.

## Hypotheses (a cell uses the median over seeds of each metric; "supported" if it holds in the stated number of cells)
- R1 (competitive with the strongest baseline): on fault rows, RMSE(TCF) <= 1.10 x min RMSE over
  {trimmed mean, Huber, DL random effects, input gate + MoNIG, MoNIG end-to-end, Gaussian-IVW}; in >= 6 of 9 cells.
- R2 (in-distribution faults): on swap faults, RMSE(TCF) < RMSE(input gate + MoNIG) on fault rows in
  >= 4 of 5 seeds, for both benchmarks.
- R3 (calibrated intervals): conformal TCF coverage on clean test rows in [0.85, 0.95] and on fault
  rows >= 0.80; in >= 6 of 9 cells. Contrast (descriptive): conformal MoNIG coverage on fault rows.
- R4 (calibrated flag): false-alarm rate on clean test rows <= 0.03 and detection rate on fault rows
  >= 0.50; in >= 6 of 9 cells.
- R5 (source identification): AUROC(TCF residual) >= 0.90 and > AUROC(-MoNIG trust); in >= 6 of 9 cells.
- R6 (generality): fault-row RMSE(Gaussian-IVW) >= 2 x RMSE(TCF); in >= 6 of 9 cells.
Descriptive: clean-row and all-row RMSE, interval width, interval score, per-source evidence (nu) on
faulty vs healthy inputs, selective prediction (RMSE of the 80% of rows with the lowest TCF Q vs.
lowest MoNIG total variance), day-block bootstrap intervals for Intel (TCF minus the best baseline).

## Contingencies
All results are reported, including those against the hypotheses.
