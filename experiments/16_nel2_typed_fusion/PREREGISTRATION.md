# Experiment 16 — Typed evidential fusion vs MoNIG (NEL-2 main experiment; preregistration)

Written and committed to git on 2026-09-25, BEFORE this experiment's script is run on any data.
No API calls; CPU only. Code: `nel/typed_fusion.py` (tested in `tests/test_typed_fusion.py`),
`run.py` in this folder.

## Question
MoNIG-style fusion of Normal-Inverse-Gamma (NIG) sources absorbs between-source disagreement into
beta (T1 non-identifiability, T2 asymptotic bias, checked numerically in the tests). Does a typed
fusion rule (TEF: aleatoric, epistemic and conflict kept apart; location = precision-weighted mean
unless Cochran's Q rejects agreement at level 0.99, then weighted median; epistemic scale c
calibrated on clean validation data) give (i) lower error under conflict without cost in clean data,
(ii) better-calibrated predictive intervals, (iii) correct attribution of the uncertainty?

## Data
- **Synthetic** (as experiment 09, K = 5): f(x) = sin(3x) + 0.3x, heteroscedastic noise (sd 0.15,
  0.8 for x >= 0.8). Each source is a deep evidential regression (DER) network trained on a noisy
  copy of x. Test regimes (500 points each): clean (x in [-2, 0.6]); noise (x in [1, 2]); conflict
  (x in [-2, 0.6], sources 4 and 5 receive x + 1.2, i.e. two faulty of five); ignorance (x in [3, 4]).
  Validation: 500 clean points from the training distribution (for c).
- **Intel Berkeley Lab** (real intermittent sensor faults, as experiment 11): target mote with most
  valid readings; K = 5 nearest motes as sources (temperature, humidity, light); train days 0-6 on
  rows with all sources valid (subsample 5,000), validation days 7-8 rows with all sources valid (for
  c), test days >= 9; regimes by number of faulty sources in the row (0 = clean; 1-2 = fault; 3+ =
  majority faulty, reported separately, outside the hypotheses since the median's breakdown point is
  1/2).
- **UCI Air Quality** (sensor drift, as experiment 10): target CO(GT), K = 5 chemical sensors (each
  with T, RH, AH); chronological split 60/20/20. No fault labels: descriptive only.
Five seeds (0-4) for every dataset. DER: 2 hidden layers of 64, lambda = 0.01, Adam 5e-3, 300
epochs (synthetic) / 200 epochs (real), batch 256/512.

## Methods compared
MoNIG; unweighted mean of sources; precision-weighted mean (always); median (always); weighted
median (always); DerSimonian-Laird random effects (location with weights 1/(E_k + tau2), variance
ale + 1/sum w* ); TEF (c calibrated); TEF with c = 1 (ablation).

## Measures
RMSE per regime; 90% central predictive interval under a normal approximation with variance
ale + epi (MoNIG: its own ale + epi; TEF: typed ale + epi; DL: ale + 1/sum w*): coverage and mean
width per regime; aleatoric ratio (conflict or fault regime / clean regime) for MoNIG and TEF;
AUROC of conflict/fault vs clean for TEF's Q, MoNIG's aleatoric, the variance of source means.
95% bootstrap intervals over test points for RMSE differences (2,000 resamples).

## Hypotheses (synthetic and Intel Lab; a hypothesis holds on a dataset if it holds in >= 4 of 5 seeds)
- H1 (accuracy under conflict): RMSE(TEF) < RMSE(MoNIG) in the conflict regime (synthetic) / fault
  regime (Intel), with the 95% bootstrap interval of the difference below 0.
- H2 (no cost, best of both): overall RMSE(TEF) <= 1.02 x min(RMSE(MoNIG), RMSE(median always)).
- H3 (calibration): |coverage(TEF) - 0.90| < |coverage(MoNIG) - 0.90| in the conflict / fault regime.
- H4 (attribution): aleatoric ratio (conflict or fault / clean) >= 2 for MoNIG and within [0.8, 1.25]
  for TEF.
- H5 (detection): AUROC(TEF's Q) >= AUROC(MoNIG's aleatoric) for conflict/fault vs clean.
Air Quality: all measures reported descriptively.

## Contingencies
If the Intel Lab download fails, the experiment reports synthetic and Air Quality only and says so.
All results are reported, including those against the hypotheses.
