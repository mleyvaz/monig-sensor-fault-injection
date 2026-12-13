"""Experiment 17: confirmatory test of typed consensus fusion (TCF) on new Intel Lab targets.
See PREREGISTRATION.md. Writes results/nel2_confirmatory/intel_targets.json."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nel.typed_fusion import calibrate_c, consensus_fuse, heterogeneity, monig_fuse, typed_fuse  # noqa: E402

spec = importlib.util.spec_from_file_location("run16", ROOT / "experiments" / "16_nel2_typed_fusion" / "run.py")
r16 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r16)
K, SEEDS, Z90 = 5, [0, 1, 2, 3, 4], norm.ppf(0.95)
OUT = ROOT / "results" / "nel2_confirmatory"
OUT.mkdir(parents=True, exist_ok=True)


def build(df, locs, target):
    dist = np.hypot(locs["x"] - locs.loc[target, "x"], locs["y"] - locs.loc[target, "y"]).drop(target).sort_values()
    train_valid = df[df["day"] < 7].groupby("moteid")["valid"].mean()
    sources = [int(m) for m in dist.index if train_valid.get(m, 0) >= 0.5][:K]
    first = lambda m: df[df["moteid"] == m].drop_duplicates("epoch").set_index("epoch")  # noqa: E731
    tg = first(target)
    tg = tg[tg["valid"]]
    tab = pd.DataFrame({"y": tg["temperature"], "day": tg["day"]})
    for k, m in enumerate(sources):
        s = first(m)
        for col in ("temperature", "humidity", "light", "valid"):
            tab[f"{col}{k}"] = s[col]
    return tab.dropna(), sources


def run_target(tab):
    Vd = tab[[f"valid{k}" for k in range(K)]].astype(bool).to_numpy()
    tr = (tab["day"] < 7).to_numpy() & Vd.all(1)
    va = ((tab["day"] >= 7) & (tab["day"] < 9)).to_numpy() & Vd.all(1)
    te = (tab["day"] >= 9).to_numpy()
    nf = (~Vd).sum(1)[te]
    feat = lambda k: tab[[f"temperature{k}", f"humidity{k}", f"light{k}"]].to_numpy(float)  # noqa: E731
    Xs = [(feat(k) - feat(k)[tr].mean(0)) / (feat(k)[tr].std(0) + 1e-9) for k in range(K)]
    y = tab["y"].to_numpy(float)
    yt = y[te]
    regimes = {"clean": nf == 0, "fault": (nf >= 1) & (nf <= 2), "majority_faulty": nf >= 3}
    res = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        idx = np.where(tr)[0]
        if len(idx) > 5000:
            idx = rng.choice(idx, 5000, replace=False)
        models = [r16.train(Xs[k][idx], y[idx], seed * 10 + k, 200, 512) for k in range(K)]
        Gv, Vv, Av, Bv = r16.predict(models, [X[va] for X in Xs])
        c = calibrate_c(Gv, Bv / (Vv * (Av - 1)))
        G, V, A, B = r16.predict(models, [X[te] for X in Xs])
        M = monig_fuse(G, V, A, B)
        T = typed_fuse(G, V, A, B, c=c)
        C = consensus_fuse(G, V, A, B, c=c)
        Evar = B / (V * (A - 1))
        _, gw, w, _ = heterogeneity(G, Evar, c)
        meth = {"TCF": (C["loc"], C["ale"] + C["epi"]), "MoNIG": (M["loc"], M["ale"] + M["epi"]),
                "mean": (G.mean(1), None), "wmean": (gw, None), "TEF": (T["loc"], T["ale"] + T["epi"])}
        R = {"seed": seed, "c": c, "rmse": {}, "coverage90": {}, "width90": {}, "flag_rate": {}}
        for reg, m in regimes.items():
            if not m.any():
                continue
            for nm, (loc, var) in meth.items():
                e = loc[m] - yt[m]
                R["rmse"].setdefault(nm, {})[reg] = r16.rmse(e)
                if var is not None:
                    sd = np.sqrt(np.maximum(var[m], 1e-12))
                    R["coverage90"].setdefault(nm, {})[reg] = float(np.mean(np.abs(e) <= Z90 * sd))
                    R["width90"].setdefault(nm, {})[reg] = float(np.mean(2 * Z90 * sd))
            R["flag_rate"][reg] = float(C["flag"][m].mean())
        cl, fa = regimes["clean"], regimes["fault"]
        R["ci_TCF_minus_MoNIG_fault"] = r16.boot_ci(C["loc"][fa] - yt[fa], M["loc"][fa] - yt[fa], seed)
        R["ale_ratio"] = {"TCF": float(C["ale"][fa].mean() / C["ale"][cl].mean()),
                          "MoNIG": float(M["ale"][fa].mean() / M["ale"][cl].mean())}
        res.append(R)
        print("  seed", seed, "fault RMSE", {n: round(v["fault"], 2) for n, v in R["rmse"].items()}, flush=True)
    return {"regime_counts": {r: int(m.sum()) for r, m in regimes.items()}, "per_seed": res}


def main():
    tab0, target0, _ = r16.load_intel()  # loads the data (and the exp-16 target, which is excluded)
    data = ROOT / "data" / "raw" / "intellab"
    cols = ["date", "time", "epoch", "moteid", "temperature", "humidity", "light", "voltage"]
    df = pd.read_csv(data / "data.txt.gz", sep=r"\s+", header=None, names=cols, on_bad_lines="skip",
                     compression="gzip", dtype={"date": str, "time": str})
    df = df.dropna(subset=["epoch", "moteid", "temperature", "humidity", "light", "voltage"])
    df = df[(df["moteid"] >= 1) & (df["moteid"] <= 54)]
    df["moteid"] = df["moteid"].astype(int)
    df["epoch"] = df["epoch"].astype(int)
    df["ts"] = pd.to_datetime(df["date"] + " " + df["time"], errors="coerce")
    df = df.dropna(subset=["ts"])
    df["day"] = (df["ts"] - df["ts"].min()).dt.days
    df["valid"] = (df["temperature"] >= 5) & (df["temperature"] <= 50) & (df["voltage"] >= 2.3)
    locs = pd.read_csv(data / "mote_locs.txt", sep=r"\s+", header=None, names=["moteid", "x", "y"]).set_index("moteid")
    ranking = [int(m) for m in df[df["valid"]].groupby("moteid").size().sort_values(ascending=False).index]
    assert ranking[0] == target0
    out, used = {}, 0
    for target in ranking[1:]:
        if used == 3:
            break
        tab, sources = build(df, locs, target)
        te = (tab["day"] >= 9).to_numpy()
        nf = (~tab[[f"valid{k}" for k in range(K)]].astype(bool).to_numpy()).sum(1)[te]
        n_fault = int(((nf >= 1) & (nf <= 2)).sum())
        if n_fault < 100:
            out[f"skipped_{target}"] = {"reason": f"only {n_fault} fault rows"}
            print("skip target", target, n_fault, flush=True)
            continue
        print("target", target, "sources", sources, flush=True)
        out[str(target)] = {"sources": sources, **run_target(tab)}
        used += 1
    (OUT / "intel_targets.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
