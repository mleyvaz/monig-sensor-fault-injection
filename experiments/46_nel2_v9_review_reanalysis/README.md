# Exp. 46 — EXPLORATORY / POST HOC: re-analyses requested by an external hostile review of v8 (plan written before running)

Planned 2026-10-13, after a review of manuscript v8 (verdict REJECT; nine major findings) and **before any script of
this folder was run**. Nothing here is confirmatory: every analysis was designed after the results of Studies 1-8 were
known, and it is reported as post hoc in the manuscript. No hypothesis is "supported" or "not supported" by this folder;
it reports estimates and intervals. Seeds are fixed in the scripts.

## What is rerun and what is new
* `s8_flags.py` re-parses the raw SensEURCity files to keep the *type* of each provider flag (experiment 42 kept one
  pooled boolean). It must reproduce experiment 42's `fault` vector exactly.
* `s8_run.py` reruns the six runs of experiment 42 (same code path, same seeds) and must reproduce every recorded RMSE.
  It adds, without changing anything upstream: (a) per-source half-widths from clean validation residuals (95% quantile
  of |y - gamma_k|) for the Brooks-Iyengar rule; (b) a MoNIG model trained end-to-end with the published objective
  (see below); (c) per-row outputs.
* `intel_run.py` reruns the 27 Intel runs of experiments 20/43 (same code path, same seeds) and must reproduce every
  recorded fault-row RMSE. Same additions, plus the per-source outputs and the test day of each row, which experiments
  20/43 did not save.
* `analyze.py` computes everything below from the saved rows. `check_theory.py` checks Propositions 1-3 numerically.

## Two added rules (fixed before running)
1. **Brooks-Iyengar** (the classical precedent named by the review): source k contributes the interval
   gamma_k +/- h_k, h_k = 95% quantile of |y - gamma_k| on that source's clean validation rows; tolerated faults
   f = ceil(K/2) - 1; regions covered by at least K - f intervals are found by a sweep, and the output is the mean of
   their midpoints weighted by the number of covering intervals. If no region reaches K - f, the regions of maximal
   coverage are used.
2. **MoNIG, end-to-end with the published objective ("MoNIG full")**. The official code
   (github.com/MaHuanAAA/MoNIG, commit 2be09ed, cloned to `third_party/MoNIG_official`, not redistributed: it has no
   licence file) is a transformer system for three sequence modalities (language, audio, video) whose data are
   distributed through a Baidu link; it cannot be run on tabular sensor data as it is. What is run here is its
   *objective and fusion*, loaded from the official `src/utils.py` (`moe_nig`, `criterion_nig`): one encoder per source
   with the official output parametrisation (`softplus` evidence, alpha = softplus + 1), a **pseudo-modality** built as
   in the official `CombModel` (a second set of encoders whose hidden states are concatenated and projected to a fifth
   NIG), sequential `moe_nig` over the sources and the pseudo-modality, and the loss = sum of `criterion_nig` over each
   source, the pseudo-modality and the fused NIG, risk weight 0.01. Training protocol of the official `main.py`:
   Adam, lr 1e-3, batch 32, gradient clipping 0.8, 40 epochs, ReduceLROnPlateau(patience 20, factor 0.1) on the
   validation L1 loss of the fused prediction, and the epoch with the best validation loss is kept. Encoders are MLPs
   (two hidden layers of 64 units) because the inputs are feature vectors, not sequences. Training rows: the same rows
   as the other rules on Intel; on SensEURCity the minutes of the training phase with all 14 units present and
   unflagged (chronological 80/20 train/validation split, at most 20,000 training rows drawn with the run's seed).
   This is the published *objective*, not the published *system*; the manuscript must say so.

## Fixed comparisons (no winner selection)
Pairs, always "A - B" on the same rows: gate+median - MoNIG (post hoc); gate+median - median; gate+median - gate+MoNIG;
gate+median - Huber; gate+median - MoNIG full; gate+median - Brooks-Iyengar; median - MoNIG; median - MoNIG full; on Intel also
TCF - gate+median. Metrics for each: RMSE; median absolute error (MedAE); 95th percentile of the absolute error (Q95);
trimmed RMSE (each rule's RMSE after dropping its own 1% largest squared errors, at least one row).
Intervals: percentile 95%, 2,000 cluster-bootstrap draws.
* SensEURCity cluster = **fault episode**: a maximal run of fault rows (1-6 flagged units) in which consecutive fault
  rows are at most 10 minutes apart. Sensitivity: cluster = calendar day. Reported per run and pooled over the three
  seeds of a direction (same episodes; squared errors stacked).
* Intel cluster = **test day**. Reported per run and at **building level**: for each temporal origin the fault rows of
  the three targets and three seeds are stacked and calendar days are resampled jointly (one building; the origins
  have nested test periods and are not independent).

## Selection-aware interval for "TCF minus the best other rule" (Intel)
Experiments 19/20 selected the best alternative on the fault rows and then bootstrapped TCF minus that rule. Here the
selection is repeated inside every day-block bootstrap draw (the statistic is RMSE(TCF) - min over the alternatives of
their RMSE in that draw), with the same set of alternatives as experiment 20. Reported next to the recorded naive
intervals, with the count of conclusions that change. The benchmark cells of experiment 20 saved no rows and are not
redone; their selected-comparator intervals will be removed from the manuscript.

## Unit-matched evidence (no pooling across units)
For source k and each of its flagged minutes on a fault row, the control is the same source's own unflagged minutes
on clean rows: SensEURCity, within +/-60 minutes (same target level and weather); if none, the row is counted as
unmatched and excluded (a +/-1 day window is reported as sensitivity). Intel (faults persist, so there are no nearby
clean minutes): the same source's clean test rows whose target is within +/-1 degree C of the fault row's target; if
none, all of that source's clean test rows (reported separately). Log-ratio = log nu_k(fault minute) - log
median nu_k(controls). Reported: per-unit median ratio (units with at least 5 matched flagged minutes), the number of
units above and below one, the within-unit pooled median ratio with a cluster-bootstrap interval, and the v8 pooled
cross-unit ratio next to it. Also the between-unit spread of clean evidence (max/min of the units' median clean nu),
which is what could drive a pooled ratio.

## Study 8 by fault type (the gate shares a criterion with some flags)
Flag categories from the provider strings: outlier (`Outliers*`), values (`High_values`, `Low_values`), TRH (`T.*`,
`Rh.*`), inv (`Inv.`). Fault rows are split (i) by whether any flagged unit carries an outlier or values flag
(signal-based flags, closest to the gate's criterion) and (ii) by whether the gate fired on any flagged unit
("gate-silent" fault rows). All fixed comparisons are reported on each subset with episode-level intervals.

## Honest reporting rule
If a v8 headline shrinks or disappears under these analyses, the manuscript is rewritten to say so.

## Addendum 1 (2026-10-14, after the first review of v9 and BEFORE running `addendum.py`)
Still exploratory and post hoc; it uses only the saved rows of the reruns above (no retraining).
1. **Dominant episode (SensEURCity).** For each direction and the fixed pairs gate+median - MoNIG, gate+median - median,
   gate+median - MoNIG full and gate+median - Brooks-Iyengar (RMSE and median absolute error): (a) the pooled analysis
   above repeated without the largest fault episode; (b) a delete-one-episode jackknife of the pooled difference
   (range of the leave-one-out estimates and the jackknife standard error); (c) the episode-weighted difference
   (mean over episodes of the per-episode difference in mean absolute error) next to the row-weighted one.
2. **Seed conditionality.** Per run (direction x seed) the same pairs with their episode intervals are already in
   summary.json; the addendum lists them side by side, with the between-seed range.
3. **Brooks-Iyengar-style adaptation diagnostics.** For every run: share of rows on which the fallback (no region
   covered by K - f intervals) was used, on clean and on fault rows; empirical coverage of the per-source intervals
   gamma_k +/- h_k for healthy and for faulty sources on test rows; and a sensitivity of the fused output to the
   nominal level of h_k (0.90 and 0.99 instead of 0.95) on fault rows (RMSE and median absolute error).
4. **Compact replay files.** Per run, the absolute errors of every rule on fault (and in-range fault) rows, with the
   cluster labels, saved as float32 in `results/compact/` so that the paired intervals can be replayed without the
   per-row model outputs.
