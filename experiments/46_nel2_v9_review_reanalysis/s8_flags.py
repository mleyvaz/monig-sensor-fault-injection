"""Exp. 46: provider flag *types* for Study 8 (experiment 42 kept one pooled boolean). Same row filter as
experiment 42's prep.py; asserts that its `fault` vector is reproduced exactly.
python s8_flags.py <path to senseurcity_data_v02>   ->  results/s8_flags.npz"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import claude_progress

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/raw/senseurcity/senseurcity_data_v02"
C42 = ROOT / "experiments/42_nel2_senseurcity/cache"
FLAGS = ["NO2_B43F_P1_flag", "NO_B4_P1_flag", "CO_A4_P1_flag"]
CATS = {"outlier": "Outlier", "values": "values", "trh": "T\\.m|Rh\\.m", "inv": "Inv"}
FAULT = "Outlier|Inv|values|T\\.m|Rh\\.m"

md = pd.read_csv(RAW / "metadata/metadata_dates.csv")
md = md[md.City == "Zagreb"].set_index("ASEs")
units = sorted(p.stem for p in C42.glob("*.npz"))
out = {}
for j, u in enumerate(units):
    claude_progress("-n", "s8-flags", f"{j}/{len(units)}", u)
    m = md.loc[u]
    ts = lambda x: pd.Timestamp(x).tz_localize(None)  # noqa: E731
    ph = [(1, ts(m.First_Col_Start), ts(m.First_Col_End)), (2, ts(m.Second_Col_Start), ts(m.Second_Col_End))]
    parts = []
    for ch in pd.read_csv(RAW / "dataset" / f"Zagreb_{u}.csv", usecols=["date", "Ref.NO2"] + FLAGS, chunksize=50000, dtype=str):
        dt = pd.to_datetime(ch["date"], format="%Y-%m-%dT%H:%M:%SZ", utc=True).dt.tz_localize(None)
        phase = np.zeros(len(ch), np.int8)
        for k, a, b in ph:
            phase[((dt >= a) & (dt <= b)).to_numpy()] = k
        keep = (phase > 0) & ch["Ref.NO2"].notna().to_numpy()
        if not keep.any():
            continue
        fl = ch[keep][FLAGS].fillna("").agg(",".join, axis=1)
        parts.append(pd.DataFrame({"t": (dt[keep].astype("int64") // 60_000_000_000).to_numpy(),
                                   "fault": fl.str.contains(FAULT).to_numpy(),
                                   **{c: fl.str.contains(rx).to_numpy() for c, rx in CATS.items()}}))
    d = pd.concat(parts, ignore_index=True)
    ref = np.load(C42 / f"{u}.npz")
    assert np.array_equal(d.t.values, ref["t"]) and np.array_equal(d.fault.values, ref["fault"]), u
    assert np.array_equal(d.fault.values, d[list(CATS)].any(axis=1).values), u
    for c in CATS:
        out[f"{u}_{c}"] = d[c].values
    print(u, len(d), {c: int(d[c].sum()) for c in CATS}, flush=True)
(HERE / "results").mkdir(exist_ok=True)
np.savez_compressed(HERE / "results/s8_flags.npz", units=np.array(units), **out)
claude_progress("-n", "s8-flags", "done", f"{len(units)} units")
print("flags reproduced experiment 42's fault vector for", len(units), "units")
