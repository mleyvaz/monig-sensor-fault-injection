#!/usr/bin/env bash
# Re-computes everything behind the article's tables, one process at a time. Needs the raw data (see DATA.md).
# Existing outputs are skipped by the run scripts; move results/ away to recompute from zero. Takes several hours.
set -e
cd "$(dirname "$0")"
TARGETS="31 45 47"; DIRS="D1 D2"; SEEDS="0 1 2"
# pre-registered run (exp. 48)
python intel48.py $TARGETS
for d in $DIRS; do python s8_48.py $d $SEEDS; done
python analyze48.py
# revision runs: 48b repeats the exp. 48 windows with per-row dumps, 48c is the confirmation on new windows
for m in b c; do
  for t in $TARGETS; do python intel48b.py $m $t; done
  for d in $DIRS; do for s in $SEEDS; do python s8_48b.py $m $d $s; done; done
done
python check48b.py                       # 48b must reproduce exp. 48 exactly
for m in b c; do python fine48.py $m; done   # corrected frame (amendment 5)
python grid48.py
python secondary48.py
python gate_fallback48b.py
python analyze48b.py b
python analyze48b.py c
python make_fig48b.py
python manifest48.py
