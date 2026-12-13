# Exp. 47 — EXPLORATORY / POST HOC: v10 analyses requested by the round-2 review of NEL-2 v9.1 (plan written before running)

Planned 2026-10-14, after the round-2 review (verdict REJECT) and **before any script of this folder was written or
run**. Everything here is exploratory and post hoc: the data, models and earlier results are known. The manuscript must
say so. Nothing is "confirmed"; the folder reports estimates, intervals and pre-stated expectations, and says when an
expectation fails. Seeds are fixed below and in the scripts.

Inputs reused: the per-row outputs of exp. 46 (`../46_nel2_v9_review_reanalysis/results/rows/*.npz`, 27 Intel runs and 6
SensEURCity runs), the SensEURCity cache of exp. 42, and the training code of exp. 16/19/20/42/46. Model states were
not saved by exp. 46, so they are **retrained here with the same code and seeds**; each retrained run must reproduce the
saved per-source outputs `G` of exp. 46 (max abs difference < 1e-6 in target units), otherwise the run is reported as
not reproduced and the rows of exp. 46 are kept for everything that does not need the model.

## Task 1 — Validity without fault labels (reference-defined invalid outputs)
Question: does the evidence a source reports track the error of its own output, measured against the reference value
`y`, without using the operational fault labels (Intel rule, SensEURCity provider QC flags) or the gate?

* **Reference-invalid output.** Source k at a test row is *reference-invalid* when |y - G_k| > q99_k, q99_k = 99%
  quantile of |y - G_k| on that source's clean validation rows (the same rows and residuals that give `hw` at 95% in
  exp. 46). q99_k needs the validation predictions, hence the retraining above. Sensitivity: q99.9_k.
  Caveat to state: it marks a wrong *output*, not a physically broken sensor; on Intel the target is another mote.
* **Evidence forms.** nu (`V`, the MoNIG weight), total evidence 2nu + alpha (Amini et al.'s Phi), and the MoNIG weight
  share nu_k / sum_j nu_j.
* **Association (within source).** Per run and source, Spearman rho between each evidence form and |y - G_k| on all test
  rows; 95% percentile interval from 1,000 cluster-bootstrap draws over calendar days (Intel and SensEURCity).
  Summary over source-run pairs: median rho, number of pairs with interval above 0, below 0, containing 0.
  A validity signal would give rho < 0 (more evidence, smaller error).
* **Discrimination (within source).** Per run and source with >= 20 reference-invalid and >= 20 valid test rows: AUROC
  of nu for "valid" (higher nu should mean valid; AUROC < 0.5 = evidence points the wrong way), and the median ratio
  nu(invalid rows) / nu(valid rows). Day-bootstrap interval of the pooled within-source AUROC per dataset (pairs
  stacked by day; AUROC computed per source and averaged, so no cross-unit pooling of nu).
* **Within-row comparison.** On rows with at least one reference-invalid and one valid source: share of rows where the
  invalid source with the largest error reports more nu than the median nu of the valid sources (0.5 = no signal).
* **Fixed comparisons on reference-invalid rows.** Rows with a *minority* of reference-invalid sources (Intel 1-2 of 5;
  SensEURCity 1-6 of 14, the same counts as the operational regimes) and, as sensitivity, rows with any. Pairs, metrics
  and bootstrap of exp. 46 (`analyze.py`: RMSE, MedAE, Q95, trimmed RMSE; 2,000 draws): Intel clusters = test day, per
  run and building level per origin; SensEURCity clusters = episodes of reference-invalid rows (gap <= 10 min) and day,
  per run and pooled per direction. Rows are also split by whether they carry an operational flag.
* **Agreement of operational labels with the reference criterion.** Per (row, source): 2x2 table of operational flag
  vs reference-invalid, sensitivity, precision, Cohen's kappa; per row: flagged row vs reference-invalid row. Also for
  the gate (fired vs reference-invalid).
* **Expectations stated now.** E1.1: median within-source rho(nu, error) is not clearly negative (the thesis). E1.2: the
  within-source AUROC of nu for validity is near or below 0.5. E1.3: gate + median beats post hoc MoNIG on
  reference-invalid Intel rows; on SensEURCity the difference is mainly in the tail. E1.4: agreement between operational
  labels and reference-invalid outputs is partial (kappa < 0.6). Any failure is reported as such; if rho is clearly
  negative the thesis is weakened and the text says so.

## Task 2 — Abrupt faults versus gradual drift on the same system (SensEURCity, controlled injection)
* **Models.** The six SensEURCity runs (D1, D2 x seeds 0, 1, 2) retrained with the exp. 42/46 code and seeds (per-source
  DER, gate thresholds, Brooks-Iyengar half-widths, MoNIG trained with the published objective), plus the Task 3 models.
  If the total training passes about 3 h, seeds are cut (seed 0 of each direction first) and this is declared.
* **Windows.** Per direction, W = 8 non-overlapping windows of L = 240 consecutive test minutes (gaps <= 2 min) with
  every unit present and unflagged, drawn with `numpy.random.default_rng(4700 + 0|100)` (D1|D2) among all eligible
  windows; the same windows serve the three seeds.
* **Injection.** One unit at a time (all 14 units in every window), on its raw NO2 electrochemical signal
  (`NO2_B43F_P1`, feature 0), before standardisation; the other units are untouched. delta = m x sd of that feature on the
  unit's DER training rows, m in {2, 5, 10}; sign drawn once per (window, unit) with the same rng and shared by all fault
  types. Types: **step** (x + delta from the first minute); **stuck** (x frozen at its value in the first minute; no m);
  **spikes** (x + delta on a random 5% of the minutes, positions fixed per (window, unit)); **drift** (x + delta * i / L,
  i = 1..L, final magnitude equal to the step's).
* **Rules.** Post hoc MoNIG, mean, median, trimmed mean, Huber, gate + MoNIG, gate + median, Brooks-Iyengar-style
  adaptation, MoNIG with the published objective, RELIABLE-BA (both variants of Task 3). The gate uses the same
  thresholds (99.9% of validation max |z|).
* **Metrics.** Over the window minutes of each (window, unit) cell: RMSE and MedAE of each rule; excess RMSE over the same
  rule on the uninjected window; for drift also on the last third of the window. Injected source: median log ratio of
  nu (injected / uninjected) and share of minutes with ratio > 1; gate firing rate. Fixed pairs: gate+median - MoNIG,
  gate+median - median, median - MoNIG, gate+median - MoNIG full, gate+median - RELIABLE-BA (both),
  gate+median - Brooks-Iyengar; interval: 2,000 bootstrap draws over windows (cells of all units and the three seeds
  of a resampled window come together), per direction and pooled.
* **Abrupt vs gradual contrast.** Difference-in-differences: [gate+median - MoNIG]_step - [gate+median - MoNIG]_drift
  at the same m, window-bootstrap interval; same for median - MoNIG.
* **Expectations stated now.** E2.1: under step and spikes with m >= 5, the injected unit's nu does not fall
  consistently (median ratio not clearly below 1). E2.2: under step with m = 10, gate + median has lower RMSE than post
  hoc MoNIG. E2.3: under drift the gap is smaller than under step at the same m (the contrast suggested by the gas
  dataset). E2.3 can fail; if MoNIG is not better under drift on the same system, the text says that the earlier
  abrupt/drift contrast is not reproduced as an effect of fault type.

## Task 3 — Reliability-aware evidential fusion baseline: RELIABLE-BA (official code)
* **Code.** Hong et al. (KDD 2026; arXiv:2607.17601) released `github.com/yongchand/RELIABLE-BA`, MIT licence, commit
  `fec924ff7c9fd439415ff0c8baa8a3bda34d240b`. The model class `DrugDiscoveryMoNIGEmb` (per-expert evidential heads on
  each expert's score, a reliability network on a context embedding with sigmoid outputs that scale nu, alpha - 1 and
  beta, closed-form `moe_nig` aggregation) and `criterion_nig` are loaded verbatim from that checkout
  (`third_party/RELIABLE-BA`, not redistributed). Mapping: expert score = source k's DER prediction G_k (standardised by
  the target scale of the run); context embedding = concatenation of all sources' standardised inputs (Intel 15 dims;
  SensEURCity 70), standardised with training statistics as the official dataset does. Huang et al. (2025) concerns
  segmentation (classification of voxels with Dempster-Shafer and contextual discounting) and has no regression form;
  it is not run, and the text says so.
* **Training (official defaults, no further tuning, same budget as "MoNIG full").** Loss = sum of `criterion_nig` over
  the experts and the aggregated NIG, risk 0.005; Adam lr 5e-4, weight decay 1e-5, batch 64, at most 150 epochs, gradient
  clipping 1.0, ReduceLROnPlateau(patience 15, factor 0.5) on validation MAE, early stopping (patience 30), the epoch with
  the best validation MAE kept; hidden 256, dropout 0.2. Seed = 47000 + 1000 x seed (+500 for D2 / + origin x 10 + target
  on Intel).
* **Training rows (held out from the DER sources, so expert scores are out-of-sample as in the original).** SensEURCity:
  minutes of the training phase after the start of every unit's DER validation block (no DER was trained on them),
  chronological 70/30 split into RBA train / RBA validation. Intel: the two validation days of the origin, same split.
  Two variants: **RBA-clean** (rows with every source present and unflagged, like the other learned fusions) and
  **RBA-all** (every row with all sources present, flags ignored: the reliability network can then see naturally
  occurring faulty inputs; no fault label is used in training).
* **Runs.** All six SensEURCity runs and all 27 Intel runs (if Intel exceeds 1 h, origin 0 only, declared).
* **Evaluation.** Same fault rows, fixed pairs, metrics and cluster bootstrap as exp. 46 (pairs added: gate+median -
  RBA-clean, gate+median - RBA-all, RBA-all - MoNIG), on operational fault rows, on reference-invalid rows (Task 1) and
  on the injected windows (Task 2). The learned reliabilities r_k are reported for faulty vs healthy sources.
* **Expectation stated now.** E3.1: on fault rows, RBA-all is better than post hoc MoNIG but not better than
  gate + median. Whatever the result, it is reported; if RBA matches or beats gate + median the paper says so.

## Honest reporting rule
If any v9 statement shrinks or disappears under these analyses, the manuscript is rewritten to say so.

## Amendment 1 (2026-10-14, after a timing test of the RELIABLE-BA wrapper on random numbers, before any real run)
The official model loops over the experts in Python; with 14 experts a batch of 64 takes about 50 ms on this CPU, so
training on every held-out row would take close to an hour per variant and run. RELIABLE-BA is therefore trained on a
random subsample of at most 3,500 rows of its chronological training part and at most 1,500 rows of its validation part
(`default_rng(47100 + seed + 0|100)`; Intel `47100 + 10 x origin + seed + target`). The official defaults are otherwise
unchanged. The same cap applies to Intel.

## Amendment 2 (2026-10-14, after seeing only the *sizes* of the Intel RELIABLE-BA training sets, before any evaluation)
On Intel the held-out validation days hold only 190-1,300 rows with all five motes, and at origin 0 none is flagged, so
RBA-clean and RBA-all coincide there and are trained on very few rows. A third Intel variant, **RBA-trainrows**, is added:
trained on (a subsample of at most 3,500 of) the same training rows as the DER sources and "MoNIG full" (in-sample
expert scores, as for MoNIG full), validated on the clean validation days (at most 1,500 rows). Script
`intel_rba_trainrows.py`; seed 47000 + 1000 x seed + 10 x origin + target + 7. It is reported next to the other two.

## Amendment 3 (2026-10-15, compute budget; before any evaluation of Tasks 1-3)
On this machine, with the other jobs running, retraining "MoNIG full" took about 1-5 minutes per epoch instead of the
15 seconds of exp. 46, so the six SensEURCity runs would exceed the 3 h budget by far. As the plan foresaw, seeds are cut:
* Seed 0 of each direction: everything as planned (DER, MoNIG full, both RELIABLE-BA variants), and **Task 2 (injection)
  is run on seed 0 of each direction only** (2 runs x 8 windows x 14 units x 10 fault settings).
* Seeds 1 and 2: DER (for q99, Task 1) and both RELIABLE-BA variants (Task 3), but MoNIG full is not retrained
  (`NOFULL=1`); its exp. 46 test predictions are used on the observed rows.

## Amendment 4 (2026-10-15, after seeing only the size and validation MAE of the SensEURCity RELIABLE-BA fits, before any test evaluation)
On SensEURCity the held-out rows of the plan are few (D1: about 1,300 minutes with all 14 units after the last unit's
DER validation block began) and the RBA fit of D1 seed 0 stopped at epoch 2 of 33. As on Intel (amendment 2), a
variant **RBA-trainrows** is added: trained on at most 3,500 of the training rows of "MoNIG full" (minutes with all
units unflagged, chronological first 80%; in-sample expert scores, as for MoNIG full), validated on at most 1,500 of its
validation rows, seed 47000 + 1000 x seed + 0|500 + 7, subsample rng 47200 + seed + 0|100. Script `s8_rba_trainrows.py`;
in the injection it is added only if available. All three variants are reported; none is chosen by its test result.

## Amendment 5 (2026-10-15, after counting eligible windows; no injected output had been computed)
With L = 240 the first direction has only 2 non-overlapping windows in which every unit is unflagged (89 eligible
starts; the second direction has 2,607). The window length is therefore L = 120 minutes in both directions (D1: 1,212
eligible starts, D2: 6,874; 8 windows each). Drift then reaches its final magnitude over 120 minutes.

## Note on the resumption (2026-11-02; not an amendment: no design change)
The work was paused on 2026-10-15 with `s8_train.py D2 1|2` interrupted after RBA-clean, `analyze_validity.py intel`
interrupted, `inject.py D2 0` unfinished and `inject.py D1 0` reported as failed with an AssertionError. On resumption no
script of this folder was changed. The only assertion in the injection path that depends on the data is the
reproduction check of the uninjected per-source outputs (`G0` against exp. 46, < 1e-6); rerun alone, it passed in all
8 windows of both directions with a maximum difference of 0.0, and `inject.py D1 0` and `inject.py D2 0` completed
(1,120 cells each). The failure of 2026-10-15 could not be reproduced; the most likely cause is that it was started
while the D2 trainings of seeds 1-2 were being killed and restarted (logs/switch.log); its stderr was not kept. The
interrupted runs were redone as planned: `NOFULL=1 python s8_train.py D2 1|2` (amendment 3) and
`python s8_rba_trainrows.py D1|D2 1 2` (amendment 4, all three seeds), then `analyze_validity.py intel`, `... s8` and
`analyze_inject.py`. Logs of the resumed runs: `logs/*_rerun.log`, `logs/*_run2.log`, `logs/rbatr_s8_*_s12.log`.

## Amendment 6 (2026-11-02, written AFTER the first evaluation of Tasks 1 and 3; declared as such)
The plan did not say what to do with non-finite predictions. The official RELIABLE-BA aggregation returned non-finite
fused predictions on 3 test rows of SensEURCity D2 seed 0 (RBA-clean and RBA-all) and on 11 test rows of Intel target 45,
origin 1, seed 1 (RBA-clean); all 14 rows carry an operational flag (the faulty unit's raw inputs are far outside the
training range, and the reliability network's context input overflows). No other rule and no injected cell produced a
non-finite value. With them, the first run of `analyze_validity.py` gave undefined (NaN) point metrics for RBA-clean and
RBA-all on the pooled SensEURCity D2 rows. Handling, fixed now and applied to every comparison of `analyze_validity.py`:
a row on which any compared rule has a non-finite prediction is dropped from that comparison for all rules (so pairs stay
on identical rows), and the number of dropped rows is recorded (`n_nonfinite_dropped`) and reported. Dropping these rows
can only favour RELIABLE-BA (its prediction there is undefined) and changes the other rules' metrics by at most 14 rows
of tens of thousands. The first outputs are kept as `results/validity_*_v1_nan.json` for the record.
