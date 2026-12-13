# Exp. 42 — Preregistration: second real dataset with labelled abrupt faults (SensEURCity, Zagreb, NO2)

Written 2026-10-09 before any model was trained on these data. Only descriptive counts were computed beforehand:
minutes with reference NO2 and minutes with sensor flags per unit and co-location phase (col1 1,235,649 reference
minutes with 1,659 flagged; col2 735,142 with 245 flagged; flags concentrated in a few units). No fusion, error or
evidence quantity was computed. Answers the referees' request for a second real multi-source dataset with labelled
faults (NEL-2, v3 item N9; v4 review). Results are reported whatever their direction.

## Data
SensEURCity (Zenodo 10.5281/zenodo.7669644, CC BY 4.0), Zagreb. During the two co-location phases (dates in
metadata_dates.csv) all AirSensEUR units stood at the reference station ZAG_REF_IMI next to a reference NO2 analyser
(minute values). Units: those with NO2 data in both phases and at least 10,000 reference minutes in each: excluded
648157 (no NO2 data in col2), 64E03B (no col1) and 406414 (1,081 col1 minutes); K = 14 sources.
- **Source k** = one unit. Inputs: NO2_B43F_P1, NO_B4_P1, CO_A4_P1 (raw electrochemical signals, nA), SHT31TE,
  SHT31HE (temperature, RH). Target: Ref.NO2. Each source is a deep evidential regression network
  (`experiments/16_nel2_typed_fusion/run.py: train`, two hidden layers of 64, 100 epochs, batch 256), trained on that
  unit only. Inputs standardised with the training mean and s.d. of that unit (s.d. < 1e-6 -> 1); target
  standardised with the training mean and s.d. of Ref.NO2; errors reported in the original units (ppb as in the file).
- **Fault label (independent of any model):** source k is faulty at a minute if any of NO2_B43F_P1_flag,
  NO_B4_P1_flag, CO_A4_P1_flag of that unit contains OutliersMin/OutliersMax (Hampel filter of the data providers),
  Inv (manual invalidation), Low_values/High_values, or T./Rh. limit flags. Warm-up flags (W) are not faults.
- **Cross-fitting in both directions:** D1 = train on col1, test on col2; D2 = train on col2, test on col1.
  Training rows: minutes of the training phase with Ref.NO2, all five inputs present and no flag of any kind for that
  unit; a random subsample of at most 20,000 rows per unit (seeded); the last 20% of the training phase by time is
  validation (gate thresholds), the rest training. Test rows: minutes of the test phase with Ref.NO2 and all five
  inputs present for all 14 units, and no unit in warm-up (W).
- Seeds 0, 1, 2 per direction (network initialisation and subsampling).

## Regimes
clean = no faulty source; fault = 1 to 6 faulty sources; majority = 7 or more.

## Methods (fault-row and clean-row RMSE)
MoNIG (post hoc, `nel.typed_fusion.monig_fuse`); unweighted mean; unweighted median (TCF location); gate + MoNIG;
gate + median (gate: a source is dropped when its largest absolute standardised input exceeds the 0.999 quantile of
that statistic on its validation rows; if every source is dropped, all are kept); trimmed mean (drop 2 smallest and
2 largest of 14); Huber M-estimate (k = 1.345, MAD scale).

## Hypotheses (median over the 3 seeds within each direction; supported if it holds in BOTH directions)
- **H1 (evidence inversion):** on fault rows, median nu of faulty sources / median nu of healthy sources > 1.
- **H2 (accuracy):** on fault rows, RMSE(gate + median) < RMSE(MoNIG).
- **H3 (identification):** on fault rows, AUROC of |gamma_k - median_j gamma_j| for the faulty label exceeds the AUROC
  of low MoNIG trust (-nu_k / sum_j nu_j).
Secondary, no hypothesis: all methods' RMSE on clean, fault and majority rows; per-seed values; number of faulty
units per fault row; check that flagged sources are wrong: median |gamma_k - y| of faulty vs healthy sources; input-gate
hit rate on faulty and healthy sources; nu ratio per direction and seed.

## Interpretation fixed in advance
If H1 fails, the paper states that the evidence inversion seen on Intel did not replicate on these faults (and reports
by how much); likewise for H2 and H3. If a direction has fewer than 100 fault rows after filtering, it is reported as
underpowered and the hypotheses are judged on the other direction alone, stated as such.

## Files
`prep.py` (one unit at a time -> cache/*.npz), `run.py`, `results/`, `RESULTS.md`, `DEVIATIONS.md` if needed.
