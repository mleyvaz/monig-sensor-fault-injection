"""Experiment 18: TCF on MoNIG's benchmarks (superconductivity, CT slices) with injected source faults.
See PREREGISTRATION.md. Writes results/nel2_benchmarks/<dataset>.json."""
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
OUT = ROOT / "results" / "nel2_benchmarks"
OUT.mkdir(parents=True, exist_ok=True)


def load(name):
    if name == "superconductivity":
        d = pd.read_csv(ROOT / "data/raw/superconductivity/train.csv")
        y = d["critical_temp"].to_numpy(float)
        X = d.drop(columns=["critical_temp"]).to_numpy(float)
        groups = np.array_split(np.random.default_rng(0).permutation(X.shape[1]), K)
        return X, y, groups, None
    d = pd.read_csv(ROOT / "data/raw/ctslices/slice_localization_data.csv")
    y = d["reference"].to_numpy(float)
    pid = d["patientId"].to_numpy()
    X = d.drop(columns=["patientId", "reference"]).to_numpy(float)
    groups = np.array_split(np.arange(X.shape[1]), K)
    return X, y, groups, pid


def split(n, pid, rng):
    if pid is None:
        perm = rng.permutation(n)
        a, b = int(0.6 * n), int(0.8 * n)
        tr, va, te = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
        tr[perm[:a]], va[perm[a:b]], te[perm[b:]] = True, True, True
        return tr, va, te
    pats = rng.permutation(np.unique(pid))
    a, b = int(0.6 * len(pats)), int(0.8 * len(pats))
    return np.isin(pid, pats[:a]), np.isin(pid, pats[a:b]), np.isin(pid, pats[b:])


def run(name):
    X, y, groups, pid = load(name)
    res = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        tr, va, te = split(len(y), pid, rng)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Z = (X - mu) / sd
        idx = np.where(tr)[0]
        if len(idx) > 10000:
            idx = rng.choice(idx, 10000, replace=False)
        ym, ys = y[idx].mean(), y[idx].std()
        yz = (y - ym) / ys  # networks trained on standardised target; results reported in original units
        models = [r16.train(Z[idx][:, g], yz[idx], seed * 10 + k, 100, 512) for k, g in enumerate(groups)]
        Gv, Vv, Av, Bv = r16.predict(models, [Z[va][:, g] for g in groups])
        c = calibrate_c(Gv, Bv / (Vv * (Av - 1)))
        Zt = Z[te].copy()
        nt = len(Zt)
        regime = rng.integers(0, 3, nt)  # 0 clean, 1 one source faulty, 2 two sources faulty
        faulty = np.zeros((nt, K), bool)
        for i in np.where(regime > 0)[0]:
            faulty[i, rng.choice(K, regime[i], replace=False)] = True
        Xs = []
        for k, g in enumerate(groups):
            Zk = Zt[:, g].copy()
            m = faulty[:, k]
            Zk[m] = Zk[m] + 4.0 + rng.normal(0, 1, (m.sum(), len(g)))
            Xs.append(Zk)
        G, V, A, B = r16.predict(models, Xs)
        # back to original units: location * ys + ym, variances * ys^2
        G = G * ys + ym
        B = B * ys ** 2
        yt = y[te]
        M = monig_fuse(G, V, A, B)
        T = typed_fuse(G, V, A, B, c=c)
        C = consensus_fuse(G, V, A, B, c=c)
        Evar = B / (V * (A - 1))
        Q, gw, w, tau2 = heterogeneity(G, Evar, c)
        wstar = 1.0 / (c * Evar + tau2[:, None])
        Gs = np.sort(G, 1)
        meth = {"TCF": (C["loc"], C["ale"] + C["epi"]), "MoNIG": (M["loc"], M["ale"] + M["epi"]),
                "mean": (G.mean(1), None), "wmean": (gw, None), "trimmed_mean": (Gs[:, 1:-1].mean(1), None),
                "DL_random_effects": ((wstar * G).sum(1) / wstar.sum(1), None), "TEF": (T["loc"], T["ale"] + T["epi"])}
        regs = {"clean": regime == 0, "fault": regime > 0, "fault1": regime == 1, "fault2": regime == 2}
        R = {"seed": seed, "c": c, "rmse": {}, "coverage90": {}, "flag_rate": {}}
        for rg, m in regs.items():
            for nm, (loc, var) in meth.items():
                e = loc[m] - yt[m]
                R["rmse"].setdefault(nm, {})[rg] = r16.rmse(e)
                if var is not None:
                    R["coverage90"].setdefault(nm, {})[rg] = float(np.mean(np.abs(e) <= Z90 * np.sqrt(np.maximum(var[m], 1e-12))))
            R["flag_rate"][rg] = float(C["flag"][m].mean())
        cl, fa = regs["clean"], regs["fault"]
        R["ci_TCF_minus_MoNIG_fault"] = r16.boot_ci(C["loc"][fa] - yt[fa], M["loc"][fa] - yt[fa], seed)
        R["ale_ratio"] = {"TCF": float(C["ale"][fa].mean() / C["ale"][cl].mean()),
                          "MoNIG": float(M["ale"][fa].mean() / M["ale"][cl].mean())}
        res.append(R)
        print(name, "seed", seed, {n: (round(v["clean"], 2), round(v["fault"], 2)) for n, v in R["rmse"].items()}, flush=True)
    return {"n": int(len(y)), "groups": [len(g) for g in groups], "per_seed": res}


if __name__ == "__main__":
    for name in (sys.argv[1:] or ["superconductivity", "ctslices"]):
        (OUT / f"{name}.json").write_text(json.dumps(run(name), indent=1))
