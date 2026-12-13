# Exp. 42 — Deviations
1. 2026-10-09, before any model was trained: `prep.py` crashed comparing naive minute timestamps with the timezone-aware
   phase limits of metadata_dates.csv; the limits are now converted to naive UTC. No design change.
2. 2026-10-09, first run: crashed in `r16.predict` (module-level K = 5 from experiment 16) after training the first set of
   networks and before any result was computed or written; `run.py` now sets `r16.K = 14`. No design change.
