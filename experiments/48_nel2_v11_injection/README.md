# Exp. 48 — NEL-2 v11: known-truth fault injection on two real sensor networks

Design: `papers/NEL2_fusion_conflict_noise/v11/PREREGISTRO_v11.md` (commit 4516627, before any code).

Files: `bf.py` (belief-function rules + self-test on toy inputs), `common48.py` (windows, injection, rules, per-cell
summaries), `intel48.py` (Intel: retraining with the exp. 20/47 code and seeds, reproduction check against exp. 46,
injection; the pre-registration named a separate `intel_retrain.py`: retraining and injection are in one script, with
no model saved, because retraining takes ~10 s per run), `s8_48.py` (SensEURCity), `analyze48.py` (fixed analysis).
Data, saved exp. 47 models and exp. 46 rows are read from the main repository (not in git).

## Amendment 1 (2026-11-07, while unit-testing `bf.py` on toy inputs; no real row had been fused)
The pre-registered floor of 1e-12 on the Bayesian bin masses changed the meaning of Dempster's rule under conflict: with
one confident outlying source and four agreeing ones, the floor made Dempster's rule follow the majority (the toy test
gave 0.0 instead of the exact Gaussian product, 13.6). The floor is removed; bin masses are kept in the log domain, and
far-tail bins whose probability underflows use log density x bin width. With this change Dempster's rule on the
Gaussian predictives reproduces the precision-weighted mean (self-test 2 and 2b). Nothing else changes.

## Amendment 2 (2026-11-07, after the first Intel launch returned 0 eligible windows; only eligibility counts and the reproduction check (exact, max abs diff 0.0) had been seen; no fused output was computed)
Intel test rows are irregular (target-mote readings with all five sources valid are 19-67 % of the test rows; median
epoch gap 2-4) and no run of 60 consecutive test rows has all sources valid within epoch gaps <= 4 (longest: 7-51).
Intel windows are therefore L = 60 consecutive rows **of the clean test subsequence** (rows with all five sources
valid), spanning at most 1,200 epochs (about 10 h); injection is applied over those rows. Eligible starts per
(target, origin): 528-6,027. Window counts, seeds and everything else are as pre-registered.

## Execution note (2026-11-07 07:10; not a design change)
The two SensEURCity processes (one per direction, all seeds in one process, results written only at the end) stalled
for about four hours while the machine was short of memory (D1 at seed 2 window 1, D2 at seed 1 window 15) and were
stopped; nothing had been written. `s8_48.py` now writes one file per direction and seed and was relaunched as six
processes. No SensEURCity output had been seen; the Intel files were complete and had not been analysed.

## Amendment 3 (2026-11-07 07:20; POST HOC, written after seeing the Intel results of the pre-registered rules)
The pre-registered belief-function rules failed their own discretisation check on Intel (uninjected RMSE 7.5-8.1 °C
against 1.28 °C for the median). Diagnosis on clean rows of one run: the cause is not the grid but the masses. The
sources' self-reported NIG predictive standard deviations range from 3 to 2,393 °C (alpha close to 1), so Dempster's
rule on these masses equals precision weighting by self-reported variance (grid Dempster RMSE 10.16 against 10.36 for
the exact Gaussian product, median 2.11), and agreement discounting, which removes only disagreeing sources, keeps
precision-weighting the agreeing ones. The pre-registered results are reported as they are. As an EXPLORATORY,
post hoc variant, the same four rules are also computed with masses that ignore the self-reported variance: a
Gaussian per source with fixed sd = hw_k / 1.96, where hw_k is the source's 95 % absolute validation error (the
Brooks-Iyengar half-width; no labels). Codes `DSfix_*`. They are not part of any hypothesis. All runs were relaunched
(the pre-registered rules are deterministic and are checked against the first pass, kept in `results/intel_firstpass/`).
SensEURCity had not produced any output when this amendment was written.

## Amendment 4 (2026-12-06; POST HOC, written after the IJIES first-round review of manuscript 20267751; every result of exp. 48 had been seen; written and committed BEFORE any new code or run)
All analyses below answer reviewer requests and are **post hoc**, except the confirmation in 4.9, whose rule,
windows and criteria are fixed here before its data are computed. The pre-registered results (H1-H5 as reported) are
not re-specified; where a new protocol changes a contrast, both numbers are reported.

**4.1 Re-run (exp. 48b).** `intel48.py` and `s8_48.py` are re-run with the same windows, signs, spike positions,
majority subsets, seeds and models, writing to `results/48b/`. Gate: every per-cell RMSE and MedAE of every rule
already in `results/*.json` must be reproduced (max abs difference < 1e-9); otherwise stop and report. New outputs are
added, none removed: per-row dumps (`.npz`, float32) for every cell and every uninjected window: y; every rule's
prediction; per-source G, nu, alpha, beta; MoNIG normalised weights w_k = nu_k / sum_j nu_j; gate keep mask;
injected-row mask (spikes: the altered rows; other types: all rows); window day.

**4.2 Agreement discounting calibrated on validation (R1 comment 1).** New codes `DS_agree_val` and `DSfix_agree_val`:
identical to `DS_agree` / `DSfix_agree` except that the scale c_k is the 95th percentile of the agreement distance d_k
over VALIDATION rows, disjoint from the test period and selected without the injection schedule. Intel: rows with
first-validation-day <= day < first-test-day (`r20.ORIGINS`) and all five sources valid, predicted by the run's
retrained sources. SensEURCity: training-phase rows at or after the latest per-unit validation start (`vstart` of
exp. 47 `s8_train.py`), all 14 units unflagged and finite (the same joint validation rows used for RELIABLE-BA in
exp. 47), predicted by the saved exp. 47 models. The original `DS_agree` is re-labelled "offline sensitivity
analysis (scale from out-of-window test rows)". Reported: the H4b contrast with both scales, and its change.

**4.3 Discretisation diagnostics (R1 comment 2).** Script `grid48.py` on (a) all uninjected windows and (b) the
injected rows of single-source step m = 10 and of the majority step, both systems, using the 48b dumps: (i) DS_dempster
on self-reported-variance masses vs its analytic limit, the precision-weighted mean sum(G/s^2)/sum(1/s^2); (ii) grids of
256, 1024 and 4096 bins on the pre-registered frame, and a recentred frame [med(G) - R, med(G) + R],
R = max_k |G_k - med(G)| + 4 max_k s_k; (iii) for each row: log-domain normaliser, mass of the largest bin, number of
bins within 700 nats of the maximum, and whether the discounted singleton mass is zero (fallback to the median, as
coded in `bf.py`). Criterion, fixed now: the 256-bin implementation is called adequate for a rule and system if, in
at least 95 % of cells, |RMSE_256 - RMSE_4096| <= 0.05 x RMSE_4096 and |DS_dempster_256 - analytic| <= 0.05 x the
median's uninjected RMSE on 95 % of rows. Excess values of 143.91 °C (Intel) and 40.58 µg/m3 (SensEURCity) for
DS_dempster at step m = 10 are decomposed by window: per-window absolute errors, the 10 worst cells and the
self-reported s_k of the injected source in those cells.

**4.4 Reporting of already-computed rules (R1 comment 3).** Huber (k = 1.345, MAD x 1.4826 scale, 50 iterations from
the median) and Murphy (average of the K Bayesian masses combined with itself K times, i.e. m proportional to
(mean_k p_k)^K, K = 5 Intel, 14 SensEURCity; "combined K - 1 times" in the pre-registration = K copies of the averaged mass,
which is what the code does) are added to the tables from the existing results. No new computation.

**4.5 Evidence response and weights (R1 comments 4 and 6).** From the dumps: (a) log(nu_inj / nu_clean) restricted to
the altered rows (spikes); (b) for multi-source cells, "nu down" = the median over the affected sources of each
source's median log ratio < 0, plus the share of affected source-cells with falling nu; (c) the injected source's
normalised MoNIG weight before and after injection vs 1/K (the unweighted mean), its absolute residual |G_k - y|, and
the share of cells where the weight rose and MoNIG's excess exceeded the mean's, by type, m and system.

**4.6 Absolute accuracy, tails and valid outputs (R2 comment 2).** Per rule, system and setting: clean and corrupted
absolute RMSE; 95th percentile and maximum of the absolute error over rows; rate of valid outputs (finite, and no
fallback: gate with no surviving source, discounted Dempster with no singleton mass); share of rows with
|error| <= tau, tau = median_k hw_k (validation-derived half-width), and the longest run of rows above tau.

**4.7 Gate coverage (R2 comment 5).** Clean false-rejection rate (uninjected rows, per source and any source),
rejection rate on injected rows by setting, affected subset size and sign, and the per-source validation threshold.

**4.8 Fixed-mass decomposition (R2 comment 4; exploratory on the existing windows).** On fixed Gaussian masses
(sd_k = hw_k / 1.96, amendment 3): DSfix_dempster (no discount), DSfix_agree (test-row scale), DSfix_agree_val (4.2);
plus two new codes: `DScw_agree_val` (common width: sd = median_k hw_k / 1.96 for every source, validation-scale
agreement discount) and `DSstat` (static validation reliability: Shafer discount with constant r_k =
min(1, median_j hw_j / hw_k), then Dempster on the fixed masses; no agreement term).

**4.9 Confirmation of fixed-mass agreement discounting (exp. 48c; fixed now, before any 48c number exists).**
Rule under test: `DSfix_agree_val` (chosen before seeing any 48b output). New windows, same lengths, eligibility rules
and models, non-overlapping with the exp. 47 and exp. 48 windows (start distance >= L): SensEURCity W = 16 per
direction, `default_rng(5800)` (D1) / `(5900)` (D2); Intel W = 8 per (target, origin), `default_rng(5810 + 100 x
target_index + 10 x origin)`; signs, spikes and majority subsets with seed_w + 1 and seed_w + 2 as before. Fewer
windows if not available (reported). Settings: single-source step and spikes, m = 10 (primary); all others descriptive.
Criteria, per system, both required: (C1) upper 95 % bound of Delta_DSfix_agree_val - Delta_gate_median <
0.2 x (Delta_MoNIG - Delta_gate_median) (point), i.e. the H4b criterion; (C2) uninjected RMSE of DSfix_agree_val <=
1.10 x uninjected RMSE of the median (point, mean over windows). Confirmed only if C1 and C2 hold in both systems for
both settings; otherwise reported as not confirmed. Bootstrap as in section 6 of the pre-registration.

**4.10 Intervals (R2 comment 3).** In addition to the window-cluster bootstrap: (a) clusters = calendar day (windows of
the same day merged; all sources and seeds together); (b) strata = target (Intel) / direction (SensEURCity), results
reported per stratum; (c) H1: share of cells with falling nu and its 95 % interval (window-cluster and day-cluster
bootstrap), upper bound compared with 0.75, per system and per m. Population described: repeated interventions on
held-out windows of two deployments, conditional on the trained models; not independent deployments.

**4.11 Denominators (R1 comment 4).** Reported from `info`: Intel 71 windows (213 window-runs; 1,065 single-source
cells = 213 x 5 sources), SensEURCity 32 windows (96 window-runs; 1,344 = 96 x 14), with any missing window explained.

Nothing in 4.1-4.8 and 4.10-4.11 is confirmatory. No hypothesis H1-H5 is re-specified.

## Amendment 5 (2026-12-06, POST HOC; written after the first output of `grid48.py` on Intel target 31 and before any corrected computation exists)
**What was seen.** On Intel target 31 the pre-registered 256-bin implementation is NOT adequate by the 4.3 criterion
(uninjected windows: DS_dempster RMSE 9.20 °C on 256 bins, 2.57 on 4,096, analytic 2.49; only 70 % of cells within
5 % of the 4,096-bin value). Cause, from the worst cell (run 31_o1_s1, window 6, step m = 10 on source 4): the injected
source reports a predictive sd of 52,022 °C, the frame [min(G - 4s), max(G + 4s)] becomes 416,175 °C wide, each of the
256 bins is 1,626 °C wide, and Dempster's rule collapses onto one bin centred at -697 °C, whereas the exact
precision-weighted value is 20.2 °C (truth 19.4). The excess RMSE values of the pre-registered belief-function rules
on self-reported-variance masses (e.g. 143.91 °C, 40.58 µg/m3) are therefore, at least in part, numerical artefacts of
the frame, and the statement in v11 that "the grid version matched the exact one closely" (based on one clean run) is
withdrawn.

**Corrected implementation (`bf_fine.py`; same masses, same rules, same read-out; only the frame and bin width
change).** Per row: s_min = min_k s_k; frame [min_k G_k - 8 s_min, max_k G_k + 8 s_min]; bin width
h <= s_min / (4 sqrt(K)) (at least four bins per standard deviation of the Dempster product, whose sd is >= s_min /
sqrt(K)); number of bins = the next power of two >= width / h, at least 256, capped at 2^17 (rows at the cap are
counted and reported). Rationale: the Dempster combination of Gaussian masses is centred at a convex combination of
the G_k with sd <= s_min, so mass beyond 8 s_min outside the hull of the locations is negligible; broad sources become
nearly uniform on the frame, which is what their exact masses imply there. Masses are renormalised on the frame, as in
`bf.py`.

**Validation (fixed now).** (a) DS_dempster (fine) vs the analytic precision-weighted mean on every row of every
setting: adequate if |difference| <= 0.05 x the median's uninjected RMSE on >= 99 % of rows. (b) Convergence: on a
random 5 % of cells per setting (`default_rng(4850)`), every rule recomputed with h / 4; adequate if |RMSE_h -
RMSE_h/4| <= 0.05 x RMSE_h/4 in >= 95 % of those cells. If (a) or (b) fails for a rule, that rule's results are
reported as numerically unresolved.

**Reporting.** The main tables report the belief-function rules with the corrected implementation (and DS_dempster
also by its closed form); the pre-registered 256-bin values stay in the supplement, labelled as numerically unreliable
where (a) or (b) shows it. H4a and H4b are re-evaluated on the corrected values with their pre-registered criteria and
reported next to the original verdicts, both labelled. The confirmation of amendment 4.9 keeps its pre-specified
implementation (`bf.py`, 256 bins, fixed-sd masses) for its verdict; its value with the corrected implementation is
reported alongside. Requires the per-cell NIG dumps of amendment 4.1 for every cell (the Intel 48b runs that started
before the dump was extended to every cell are re-run; reproduction gate as in 4.1).

## Amendment 4 addendum (2026-12-07 04:10; POST HOC, written before computing it)
**4.12 End-to-end vs post hoc MoNIG on matched checkpoints (R2 comment 1).** Reviewer 2 noted that the post hoc MoNIG
value quoted next to end-to-end MoNIG may be the six-run aggregate. Both are reported on the SAME seed-0 checkpoints,
windows and injected cells of each SensEURCity direction (exp. 48 `SensEURCity_secondary`, 448 cells per
single-source setting): paired difference of excess RMSE, MoNIG_full - MoNIG and each RELIABLE-BA variant - MoNIG,
with the window-cluster bootstrap of the pre-registration (2,000 draws, rng 4848), for every setting. Descriptive; no
hypothesis. Script `secondary48.py`, output `results/48b/secondary48.json`. The end-to-end models exist for seed 0 only,
so no seed-matched comparison for seeds 1-2 is possible; this is stated.

**4.13 Window-level manifest (R1 comment 7).** `manifest48.py` writes, for 48b and 48c, a CSV per system with one row
per cell (run, window, start/end timestamps, setting, injected sources, sign, rule RMSEs) and a JSON manifest with
per-run seeds, SHA-256 of every checkpoint used, validation-derived scales (c_k, gate thresholds, half-widths), and
the amendment that produced each table. No new computation of results.

## Amendment 5, execution note (2026-12-07 07:40; before any corrected value was used)
The numpy implementation `bf_fine.rules` needed about 7 CPU-hours per SensEURCity file (frames of up to 2^17 bins
with K = 14). The same frame, bin width, bin masses, rules and read-out are now computed by a compiled row-by-row
implementation (`bf_fast.py`, numba). One numerical change: bin probabilities in the upper tail are computed from the
symmetric side, 1 - Phi(z_j) - (1 - Phi(z_{j+1})), instead of Phi(z_{j+1}) - Phi(z_j), which loses them to
cancellation of numbers close to 1. On test inputs the largest deviation of Dempster's rule from its closed form fell
from 0.064 to 0.006 (K = 5) and from 0.076 to 0.0014 (K = 14); Murphy, Deng and the discounted rules agree with
`bf_fine.rules` to 1e-7 or better, and on a real SensEURCity cell every rule agrees to 1e-11 (`bf_fast._selftest`).
The validation criteria of amendment 5 are applied unchanged to the outputs of `bf_fast`. Partial `bf_fine` runs
(no output file had been written) were stopped. Scope of the corrected values in 48c: only the fixed-SD and
common-SD frames, i.e. the rule under confirmation and its decomposition (the confirmation's verdict remains on
`bf.py`, as fixed in amendment 5); the self-reported-variance rules are not part of the confirmation.
