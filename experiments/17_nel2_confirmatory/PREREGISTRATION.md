# Experiment 17 — Confirmatory test of typed consensus fusion on new Intel Lab targets (preregistration)

Written and committed to git on 2026-09-25, BEFORE this experiment is run. CPU only, no API calls.

## Why
Experiment 16 (preregistered) did not support its typed fusion rule (TEF) on real data: every
method that weights the sources by their own reported confidence (MoNIG, precision-weighted mean,
weighted median, TEF) was badly hurt by faulty sensors, while the unweighted median was the best
location. From that post hoc diagnosis we propose **typed consensus fusion (TCF)**
(`nel/typed_fusion.consensus_fuse`): location = unweighted median of the source means; report =
aleatoric (median over sources of beta_k/(alpha_k-1)), epistemic ((pi/2) median E_k / K) and
conflict (Cochran's Q with scale c calibrated on clean validation, flag at level 0.99). Because the
proposal was made after seeing the data of experiment 16, it is tested here on data not used there.

## Data
Intel Berkeley Lab, same preprocessing and splits as experiment 16 (train days 0-6 on rows with all
sources valid, subsample 5,000; validation days 7-8 all-valid rows for c; test days >= 9; regimes
clean / fault (1-2 faulty sources) / majority faulty (3+)). Targets: the three motes ranked 2nd,
3rd and 4th by number of valid readings (the 1st was the target of experiments 11 and 16); for each,
K = 5 sources = the nearest motes with at least 50% valid training readings. Five seeds each.
Same DER networks and training as experiment 16.

## Methods
TCF; MoNIG; unweighted mean; precision-weighted mean; TEF (experiment 16).

## Hypotheses (per target; a hypothesis holds for a target if it holds in >= 4 of 5 seeds; the
claim is supported if it holds for at least 2 of the 3 targets)
- C1 (faults): RMSE(TCF) < RMSE(MoNIG) on fault rows, with the 95% bootstrap interval of the
  difference below 0.
- C2 (no cost): RMSE(TCF) <= 1.05 x RMSE(MoNIG) on clean rows.
- C3 (attribution): mean aleatoric on fault rows / mean aleatoric on clean rows <= 1.5 for TCF and
  >= 10 for MoNIG.
- C4 (conflict is reported): flag rate of TCF on fault rows > on clean rows (mean over seeds;
  holds for a target if true, without the seed criterion).
Descriptive: coverage and width of 90% normal intervals (variance ale + epi), majority-faulty rows.

## Contingencies
If a target has fewer than 100 fault rows in the test period, it is replaced by the next-ranked
mote, and the replacement is reported. All results are reported, including those against the
hypotheses.
