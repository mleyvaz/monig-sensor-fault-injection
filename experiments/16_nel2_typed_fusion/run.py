"""Experiment 16 (NEL-2): typed evidential fusion vs MoNIG. See PREREGISTRATION.md.

python run.py [synthetic|intel|airquality|all]   -> results/nel2_typed_fusion/<dataset>.json
"""
from __future__ import annotations

import gzip
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nel.typed_fusion import calibrate_c, heterogeneity, monig_fuse, typed_fuse, weighted_median  # noqa: E402

torch.set_num_threads(4)
OUT = ROOT / "results" / "nel2_typed_fusion"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS, LAM, K, N_BOOT = [0, 1, 2, 3, 4], 0.01, 5, 2000
Z90 = norm.ppf(0.95)


class DER(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.n = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 4))

    def forward(self, x):
        o = self.n(x)
        return o[:, 0], Fn.softplus(o[:, 1]) + 1e-6, Fn.softplus(o[:, 2]) + 1 + 1e-6, Fn.softplus(o[:, 3]) + 1e-6


def der_loss(y, g, v, a, b):
    om = 2 * b * (1 + v)
    nll = (0.5 * torch.log(np.pi / v) - a * torch.log(om) + (a + 0.5) * torch.log(v * (y - g) ** 2 + om)
           + torch.lgamma(a) - torch.lgamma(a + 0.5))
    return (nll + LAM * torch.abs(y - g) * (2 * v + a)).mean()


def train(X, y, seed, epochs, batch):
    torch.manual_seed(seed)
    m = DER(X.shape[1])
    opt = torch.optim.Adam(m.parameters(), 5e-3)
    X = torch.tensor(X, dtype=torch.float32)
    Y = torch.tensor(y, dtype=torch.float32)
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            der_loss(Y[idx], *m(X[idx])).backward()
            opt.step()
    return m


def predict(models, Xs):
    n = len(Xs[0])
    G, V, A, B = (np.zeros((n, K)) for _ in range(4))
    with torch.no_grad():
        for k, m in enumerate(models):
            out = m(torch.tensor(Xs[k], dtype=torch.float32))
            G[:, k], V[:, k], A[:, k], B[:, k] = (o.numpy().astype(float) for o in out)
    return G, V, A, B


def all_methods(G, V, A, B, c):
    """Location and predictive variance of every compared method."""
    M = monig_fuse(G, V, A, B)
    T = typed_fuse(G, V, A, B, c=c)
    T1 = typed_fuse(G, V, A, B, c=1.0)
    Evar = B / (V * (A - 1))
    Q, gw, w, tau2 = heterogeneity(G, Evar, c)
    wstar = 1.0 / (c * Evar + tau2[:, None])
    g_dl = (wstar * G).sum(1) / wstar.sum(1)
    ale_pure = T["ale"]
    out = {
        "MoNIG": (M["loc"], M["ale"] + M["epi"]),
        "mean": (G.mean(1), ale_pure + Evar.mean(1) / K),
        "wmean": (gw, ale_pure + 1.0 / w.sum(1)),
        "median": (np.median(G, 1), ale_pure + (np.pi / 2) * Evar.mean(1) / K),
        "wmedian": (weighted_median(G, w), ale_pure + (np.pi / 2) / w.sum(1)),
        "DL_random_effects": (g_dl, ale_pure + 1.0 / wstar.sum(1)),
        "TEF": (T["loc"], T["ale"] + T["epi"]),
        "TEF_c1": (T1["loc"], T1["ale"] + T1["epi"]),
    }
    diag = {"MoNIG_ale": M["ale"], "TEF_ale": T["ale"], "Q": T["Q"], "flag": T["flag"], "src_var": G.var(1),
            "MoNIG_epi": M["epi"], "TEF_epi": T["epi"]}
    return out, diag


rmse = lambda e: float(np.sqrt(np.mean(e ** 2))) if len(e) else float("nan")  # noqa: E731


def boot_ci(e1, e2, seed):
    rng = np.random.default_rng(seed)
    d = [rmse(e1[i]) - rmse(e2[i]) for i in (rng.integers(0, len(e1), len(e1)) for _ in range(N_BOOT))]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def evaluate(y, regimes, out, diag, seed, conflict_name, clean_name="clean"):
    R = {"rmse": {}, "coverage90": {}, "width90": {}}
    for reg, mask in regimes.items():
        if not mask.any():
            continue
        for name, (loc, var) in out.items():
            e = loc[mask] - y[mask]
            sd = np.sqrt(np.maximum(var[mask], 1e-12))
            R["rmse"].setdefault(name, {})[reg] = rmse(e)
            R["coverage90"].setdefault(name, {})[reg] = float(np.mean(np.abs(e) <= Z90 * sd))
            R["width90"].setdefault(name, {})[reg] = float(np.mean(2 * Z90 * sd))
        R.setdefault("flag_rate", {})[reg] = float(diag["flag"][mask].mean())
    allm = np.ones(len(y), bool)
    for name, (loc, _) in out.items():
        R["rmse"][name]["all"] = rmse(loc - y)
    cm, cl = regimes[conflict_name], regimes[clean_name]
    if cm.any() and cl.any():
        R["ci_TEF_minus_MoNIG_conflict"] = boot_ci(out["TEF"][0][cm] - y[cm], out["MoNIG"][0][cm] - y[cm], seed)
        R["ale_ratio"] = {"MoNIG": float(diag["MoNIG_ale"][cm].mean() / diag["MoNIG_ale"][cl].mean()),
                          "TEF": float(diag["TEF_ale"][cm].mean() / diag["TEF_ale"][cl].mean())}
        lab = np.r_[np.zeros(cl.sum()), np.ones(cm.sum())]
        R["auroc_conflict_vs_clean"] = {n: float(roc_auc_score(lab, np.r_[diag[n][cl], diag[n][cm]]))
                                        for n in ("Q", "MoNIG_ale", "src_var", "MoNIG_epi")}
    return R


# ----------------------------------------------------------------------------------------------
def run_synthetic():
    f = lambda x: np.sin(3 * x) + 0.3 * x  # noqa: E731
    sig = lambda x: np.where(x >= 0.8, 0.8, 0.15)  # noqa: E731
    res = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        xtr = rng.uniform(-2, 2, 4000)
        ytr = f(xtr) + rng.normal(0, 1, len(xtr)) * sig(xtr)
        models = [train((xtr + rng.normal(0, 0.05, len(xtr)))[:, None], ytr, seed * 10 + k, 300, 256) for k in range(K)]
        xv = rng.uniform(-2, 2, 500)
        Gv, Vv, Av, Bv = predict(models, [(xv + rng.normal(0, 0.05, len(xv)))[:, None] for _ in range(K)])
        c = calibrate_c(Gv, Bv / (Vv * (Av - 1)))
        xs, reg = [], []
        for r, (lo, hi) in {"clean": (-2, 0.6), "noise": (1.0, 2.0), "conflict": (-2, 0.6), "ignorance": (3, 4)}.items():
            xs.append(rng.uniform(lo, hi, 500))
            reg += [r] * 500
        x = np.concatenate(xs)
        reg = np.array(reg)
        y = f(x) + rng.normal(0, 1, len(x)) * sig(x)
        Xs = []
        for k in range(K):
            xk = x + rng.normal(0, 0.05, len(x))
            if k >= 3:
                xk = np.where(reg == "conflict", xk + 1.2, xk)
            Xs.append(xk[:, None])
        out, diag = all_methods(*predict(models, Xs), c)
        R = evaluate(y, {r: reg == r for r in ("clean", "noise", "conflict", "ignorance")}, out, diag, seed, "conflict")
        R.update(seed=seed, c=c)
        res.append(R)
        print("synthetic seed", seed, "c=%.2f" % c, {n: round(v["conflict"], 3) for n, v in R["rmse"].items()}, flush=True)
    return res


# ----------------------------------------------------------------------------------------------
def load_intel():
    data = ROOT / "data" / "raw" / "intellab"
    data.mkdir(parents=True, exist_ok=True)
    for fn in ("data.txt.gz", "mote_locs.txt"):
        p = data / fn
        if not p.exists():
            urllib.request.urlretrieve("http://db.csail.mit.edu/labdata/" + fn, p)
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
    target = int(df[df["valid"]].groupby("moteid").size().idxmax())
    locs = pd.read_csv(data / "mote_locs.txt", sep=r"\s+", header=None, names=["moteid", "x", "y"]).set_index("moteid")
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
    tab = tab.dropna()
    return tab, target, sources


def run_intel():
    tab, target, sources = load_intel()
    Vd = tab[[f"valid{k}" for k in range(K)]].astype(bool).to_numpy()
    tr = (tab["day"] < 7).to_numpy() & Vd.all(1)
    va = ((tab["day"] >= 7) & (tab["day"] < 9)).to_numpy() & Vd.all(1)
    te = (tab["day"] >= 9).to_numpy()
    nf = (~Vd).sum(1)
    feat = lambda k: tab[[f"temperature{k}", f"humidity{k}", f"light{k}"]].to_numpy(float)  # noqa: E731
    mu = [feat(k)[tr].mean(0) for k in range(K)]
    sd = [feat(k)[tr].std(0) + 1e-9 for k in range(K)]
    Xs = [(feat(k) - mu[k]) / sd[k] for k in range(K)]
    y = tab["y"].to_numpy(float)
    nft = nf[te]
    regimes = {"clean": nft == 0, "fault": (nft >= 1) & (nft <= 2), "majority_faulty": nft >= 3}
    res = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        idx = np.where(tr)[0]
        if len(idx) > 5000:
            idx = rng.choice(idx, 5000, replace=False)
        models = [train(Xs[k][idx], y[idx], seed * 10 + k, 200, 512) for k in range(K)]
        Gv, Vv, Av, Bv = predict(models, [X[va] for X in Xs])
        c = calibrate_c(Gv, Bv / (Vv * (Av - 1)))
        out, diag = all_methods(*predict(models, [X[te] for X in Xs]), c)
        R = evaluate(y[te], regimes, out, diag, seed, "fault")
        R.update(seed=seed, c=c)
        res.append(R)
        print("intel seed", seed, "c=%.1f" % c, {n: round(v["fault"], 2) for n, v in R["rmse"].items()}, flush=True)
    return {"target": target, "sources": sources, "rows": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
            "regime_counts": {r: int(m.sum()) for r, m in regimes.items()}, "per_seed": res}


# ----------------------------------------------------------------------------------------------
def run_airquality():
    SENS = ["PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)", "PT08.S4(NO2)", "PT08.S5(O3)"]
    COV = ["T", "RH", "AH"]
    d = pd.read_csv(ROOT / "data/raw/airquality/AirQualityUCI.csv", sep=";", decimal=",")
    d = d.dropna(axis=1, how="all").dropna(how="all")
    d["ts"] = pd.to_datetime(d["Date"] + " " + d["Time"], format="%d/%m/%Y %H.%M.%S")
    cols = ["CO(GT)"] + SENS + COV
    d = d[(d[cols] != -200).all(axis=1)].sort_values("ts").reset_index(drop=True)
    n = len(d)
    tr, va = np.arange(n) < int(0.6 * n), (np.arange(n) >= int(0.6 * n)) & (np.arange(n) < int(0.8 * n))
    te = np.arange(n) >= int(0.8 * n)
    feat = lambda k: d[[SENS[k]] + COV].to_numpy(float)  # noqa: E731
    Xs = [(feat(k) - feat(k)[tr].mean(0)) / (feat(k)[tr].std(0) + 1e-9) for k in range(K)]
    y = d["CO(GT)"].to_numpy(float)
    res = []
    for seed in SEEDS:
        models = [train(Xs[k][tr], y[tr], seed * 10 + k, 200, 256) for k in range(K)]
        Gv, Vv, Av, Bv = predict(models, [X[va] for X in Xs])
        c = calibrate_c(Gv, Bv / (Vv * (Av - 1)))
        out, diag = all_methods(*predict(models, [X[te] for X in Xs]), c)
        R = evaluate(y[te], {"clean": np.ones(te.sum(), bool)}, out, diag, seed, "clean")
        R.update(seed=seed, c=c)
        res.append(R)
        print("airquality seed", seed, "c=%.1f" % c, {nm: round(v["all"], 3) for nm, v in R["rmse"].items()}, flush=True)
    return {"rows": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())}, "per_seed": res}


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in (("synthetic", run_synthetic), ("intel", run_intel), ("airquality", run_airquality)):
        if which in (name, "all"):
            t0 = time.time()
            r = fn()
            (OUT / f"{name}.json").write_text(json.dumps(r, indent=1))
            print(name, "done in %.0f s" % (time.time() - t0), flush=True)
