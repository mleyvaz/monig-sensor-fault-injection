# Exp. 42 — Results (NEL-2 Study 8: SensEURCity, Zagreb, NO2)

- Preregistration: `PREREGISTRATION.md`, commit 8bed3b5, before any model was trained. Deviations: `DEVIATIONS.md`
  (two code fixes before any result: timezone in prep, module-level K). All 6 runs completed.
- Test rows (all 14 units present, no warm-up): D1 (train col1 2020, test col2 2021) 27,573 rows, 163 fault rows;
  D2 (train col2, test col1) 41,939 rows, 997 fault rows, 1 majority row. Almost all fault rows have one faulty unit
  (D1 162/163; D2 986/997).

## Verdicts (median over seeds; both directions have >= 100 fault rows)
- **H1 (faulty nu / healthy nu > 1): NOT SUPPORTED.** D1 0.022, D2 0.00002. Per run: 0.036, 0.0017, 0.022; 0.00002,
  0.00002, 1445.
- **H2 (gate + median < MoNIG on fault rows): SUPPORTED** in both directions. Fault-row RMSE (ppb), MoNIG vs
  gate + median per seed: D1 172.3/7.1, 6.4/6.6, 19.6/6.4; D2 206.6/8.5, 98.8/8.4, 628.1/7.9.
- **H3 (AUROC distance to median > low MoNIG trust): NOT SUPPORTED** (D1 0.83 vs 0.89; D2 1.00 vs 0.99, supported).

## Secondary
- Flags agree with the reference: median |error| of flagged vs unflagged sources on fault rows: D1 13.1/4.7, 7.0/4.1,
  12.4/4.4; D2 2016.8/7.3, 331.4/7.2, 486.3/6.8.
- Input-gate hit rate on faulty / healthy sources: D1 0.35 / 0.007; D2 0.99 / 0.08.
- Clean rows: all rules 7.7-9.2 (median over seeds).
- Unweighted mean fails on fault rows (120-180); trimmed mean and Huber match the median.

## Reading
The evidence that trained evidential networks report for faulty inputs is not consistently inflated, as on Intel; it
is erratic, spanning eight orders of magnitude across seeds of the same model on the same data. Confidence-weighted
fusion was therefore unstable (fault-row RMSE 6.4-628), while gate + median stayed at 6.4-8.5 in every run. Faults
here are dominated by one or two units, and in D2 by out-of-range spikes that the gate removes.
