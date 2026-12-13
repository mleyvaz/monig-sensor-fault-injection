"""Exp. 42 data preparation (see PREREGISTRATION.md). One unit at a time, chunked, cached to cache/<unit>.npz.
python prep.py <path to senseurcity_data_v02>"""
import gc
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
OUT = Path(__file__).parent / "cache"
OUT.mkdir(exist_ok=True)
UNITS_EXCLUDED = {"648157", "64E03B", "406414"}
FEATS = ["NO2_B43F_P1", "NO_B4_P1", "CO_A4_P1", "SHT31TE", "SHT31HE"]
FLAGS = ["NO2_B43F_P1_flag", "NO_B4_P1_flag", "CO_A4_P1_flag"]
FAULT = "Outlier|Inv|values|T\\.m|Rh\\.m"

md = pd.read_csv(ROOT / "metadata/metadata_dates.csv")
md = md[md.City == "Zagreb"].set_index("ASEs")
for f in sorted((ROOT / "dataset").glob("Zagreb_*.csv")):
    u = f.stem[7:]
    if u in UNITS_EXCLUDED or (OUT / f"{u}.npz").exists():
        continue
    m = md.loc[u]
    ts = lambda x: pd.Timestamp(x).tz_localize(None)  # noqa: E731
    ph = [(1, ts(m.First_Col_Start), ts(m.First_Col_End)), (2, ts(m.Second_Col_Start), ts(m.Second_Col_End))]
    parts = []
    for ch in pd.read_csv(f, usecols=["date", "Ref.NO2"] + FEATS + FLAGS, chunksize=20000, dtype=str):
        dt = pd.to_datetime(ch["date"], format="%Y-%m-%dT%H:%M:%SZ", utc=True).dt.tz_localize(None)
        phase = np.zeros(len(ch), np.int8)
        for k, a, b in ph:
            phase[((dt >= a) & (dt <= b)).to_numpy()] = k
        keep = (phase > 0) & ch["Ref.NO2"].notna().to_numpy()
        if not keep.any():
            continue
        c = ch[keep]
        fl = c[FLAGS].fillna("").agg(",".join, axis=1)
        parts.append(pd.DataFrame({
            "t": (dt[keep].astype("int64") // 60_000_000_000).to_numpy(),
            "phase": phase[keep],
            "y": c["Ref.NO2"].astype("float32").to_numpy(),
            **{q: pd.to_numeric(c[q], errors="coerce").astype("float32").to_numpy() for q in FEATS},
            "fault": fl.str.contains(FAULT).to_numpy(),
            "anyflag": (fl.str.replace(",", "") != "").to_numpy(),
            "warm": fl.str.contains("W").to_numpy(),
        }))
        del ch, c
        gc.collect()
    d = pd.concat(parts, ignore_index=True)
    np.savez_compressed(OUT / f"{u}.npz", t=d.t.values, phase=d.phase.values, y=d.y.values,
                        X=d[FEATS].to_numpy(np.float32), fault=d.fault.values, anyflag=d.anyflag.values, warm=d.warm.values)
    print(u, len(d), int(d.fault.sum()), flush=True)
    del d, parts
    gc.collect()
print("prep done")
