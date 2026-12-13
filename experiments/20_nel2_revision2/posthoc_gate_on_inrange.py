"""POST HOC (not preregistered; requested by the third referee report). How many faulty sources on Intel in-range fault rows does the input gate remove? (deterministic: the
gate depends only on standardised features, not on trained models). Read-only analysis for the paper."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
s = importlib.util.spec_from_file_location("r17", ROOT / "experiments/17_nel2_confirmatory/run.py")
r17 = importlib.util.module_from_spec(s)
s.loader.exec_module(r17)
K = 5
data = ROOT / "data" / "raw" / "intellab"
cols = ["date", "time", "epoch", "moteid", "temperature", "humidity", "light", "voltage"]
df = pd.read_csv(data / "data.txt.gz", sep=r"\s+", header=None, names=cols, on_bad_lines="skip", compression="gzip",
                 dtype={"date": str, "time": str})
df = df.dropna(subset=["epoch", "moteid", "temperature", "humidity", "light", "voltage"])
df = df[(df["moteid"] >= 1) & (df["moteid"] <= 54)]
df["moteid"], df["epoch"] = df["moteid"].astype(int), df["epoch"].astype(int)
df["ts"] = pd.to_datetime(df["date"] + " " + df["time"], errors="coerce")
df = df.dropna(subset=["ts"])
df["day"] = (df["ts"] - df["ts"].min()).dt.days
df["valid"] = (df["temperature"] >= 5) & (df["temperature"] <= 50) & (df["voltage"] >= 2.3)
locs = pd.read_csv(data / "mote_locs.txt", sep=r"\s+", header=None, names=["moteid", "x", "y"]).set_index("moteid")
out = {}
for t in (47, 45, 31):
    tab, _ = r17.build(df, locs, t)
    Vd = tab[[f"valid{k}" for k in range(K)]].astype(bool).to_numpy()
    T = tab[[f"temperature{k}" for k in range(K)]].to_numpy(float)
    day = tab["day"].to_numpy()
    for o, (dv, dt) in enumerate([(7, 9), (10, 12), (13, 15)]):
        tr = (day < dv) & Vd.all(1)
        va = (day >= dv) & (day < dt) & Vd.all(1)
        te = day >= dt
        Z = []
        for k in range(K):
            F = tab[[f"temperature{k}", f"humidity{k}", f"light{k}"]].to_numpy(float)
            mu, sd = F[tr].mean(0), F[tr].std(0)
            sd = np.where(sd < 1e-6, 1.0, sd)
            Z.append(np.abs((F - mu) / sd).max(1))
        Z = np.stack(Z, 1)
        thr = np.quantile(Z[va], 0.999, axis=0)
        drop = Z[te] > thr[None, :]
        faulty = ~Vd[te]
        nf = faulty.sum(1)
        inr = (nf >= 1) & (nf <= 2) & np.all(((T[te] >= 5) & (T[te] <= 50)) | ~faulty, 1)
        fs = faulty[inr]
        out[f"{t}/{o + 1}"] = {"rows": int(inr.sum()), "faulty_sources": int(fs.sum()),
                               "removed_by_gate": float(drop[inr][fs].mean()),
                               "rows_all_faulty_removed": float(np.mean([drop[inr][i][fs[i]].all() for i in range(fs.shape[0])])),
                               "days": int(len(np.unique(day[te][inr])))}
        print(t, o + 1, out[f"{t}/{o + 1}"], flush=True)
(ROOT / "results/nel2_revision2/gate_on_inrange.json").write_text(json.dumps(out, indent=1))
