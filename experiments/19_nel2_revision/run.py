"""Experiment 19 (NEL-2 revision study). See PREREGISTRATION.md.
python run.py [intel|superconductivity|ctslices|all] -> results/nel2_revision/<dataset>.json"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nel.typed_fusion import calibrate_c, consensus_fuse, heterogeneity, monig_fuse  # noqa: E402


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


r16 = _load("r16", ROOT / "experiments/16_nel2_typed_fusion/run.py")
r17 = _load("r17", ROOT / "experiments/17_nel2_confirmatory/run.py")
r18 = _load("r18", ROOT / "experiments/18_nel2_benchmarks/run.py")
K, SEEDS = 5, [0, 1, 2, 3, 4]
OUT = ROOT / "results" / "nel2_revision"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)


# ---------------------------------------------------------------- extra models
class Gauss(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.n = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, x):
        o = self.n(x)
        return o[:, 0], o[:, 1].clamp(-10, 10)


def train_gauss(X, y, seed, epochs, batch):
    torch.manual_seed(seed)
    m = Gauss(X.shape[1])
    opt = torch.optim.Adam(m.parameters(), 5e-3)
    X, Y = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            mu, lv = m(X[idx])
            opt.zero_grad()
            (0.5 * (lv + (Y[idx] - mu) ** 2 / lv.exp())).mean().backward()
            opt.step()
    return m


def pred_gauss(models, Xs):
    with torch.no_grad():
        out = [m(torch.tensor(X, dtype=torch.float32)) for m, X in zip(models, Xs)]
    return np.stack([o[0].numpy() for o in out], 1).astype(float), np.stack([o[1].exp().numpy() for o in out], 1).astype(float)


class E2E(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.heads = nn.ModuleList([r16.DER(d) for d in dims])

    def forward(self, Xs):
        outs = [h(x) for h, x in zip(self.heads, Xs)]
        G, V, A, B = (torch.stack([o[i] for o in outs], 1) for i in range(4))
        v = V.sum(1)
        g = (V * G).sum(1) / v
        a = A.sum(1) + (len(outs) - 1) / 2
        b = B.sum(1) + 0.5 * (V * (G - g[:, None]) ** 2).sum(1)
        return outs, (g, v, a, b)


def train_e2e(Xs, y, seed, epochs, batch):
    torch.manual_seed(seed)
    m = E2E([X.shape[1] for X in Xs])
    opt = torch.optim.Adam(m.parameters(), 5e-3)
    Xt = [torch.tensor(X, dtype=torch.float32) for X in Xs]
    Y = torch.tensor(y, dtype=torch.float32)
    for _ in range(epochs):
        perm = torch.randperm(len(Y))
        for i in range(0, len(Y), batch):
            idx = perm[i:i + batch]
            outs, fused = m([x[idx] for x in Xt])
            loss = sum(r16.der_loss(Y[idx], *o) for o in outs) + r16.der_loss(Y[idx], *fused)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m


def pred_e2e(m, Xs):
    with torch.no_grad():
        _, (g, v, a, b) = m([torch.tensor(X, dtype=torch.float32) for X in Xs])
    g, v, a, b = (t.numpy().astype(float) for t in (g, v, a, b))
    return g, b / (a - 1) + b / (v * (a - 1))


# ---------------------------------------------------------------- fusion helpers
def huber(G, k=1.345, it=20):
    loc = np.median(G, 1)
    s = 1.4826 * np.median(np.abs(G - loc[:, None]), 1) + 1e-9
    for _ in range(it):
        r = (G - loc[:, None]) / s[:, None]
        w = np.minimum(1.0, k / np.maximum(np.abs(r), 1e-12))
        loc = (w * G).sum(1) / w.sum(1)
    return loc


def gate_monig(G, V, A, B, ood, thr):
    keep = ood <= thr[None, :]
    keep[~keep.any(1)] = True
    Vk = np.where(keep, V, 1e-12)
    Ak = np.where(keep, A, 1.0 + 1e-6)
    Bk = np.where(keep, B, 1e-12)
    Kk = keep.sum(1)
    v = Vk.sum(1)
    g = (Vk * G).sum(1) / v
    a = (np.where(keep, A, 0).sum(1)) + (Kk - 1) / 2
    b = np.where(keep, B, 0).sum(1) + 0.5 * (Vk * np.where(keep, (G - g[:, None]) ** 2, 0)).sum(1)
    return g, b / (a - 1) + b / (v * (a - 1))


def conformal(loc_v, var_v, y_v, loc_t, var_t, alpha=0.1):
    """Normalised split conformal (absolute residual if var is None). Returns half-widths on test."""
    if var_v is None:
        s = np.abs(y_v - loc_v)
        q = np.quantile(s, min(1.0, (1 - alpha) * (1 + 1 / len(s))))
        return np.full(len(loc_t), q)
    s = np.abs(y_v - loc_v) / np.sqrt(np.maximum(var_v, 1e-12))
    q = np.quantile(s, min(1.0, (1 - alpha) * (1 + 1 / len(s))))
    return q * np.sqrt(np.maximum(var_t, 1e-12))


rmse = r16.rmse


def fuse_all(G, V, A, B, gmu, gvar, e2e, ood, thr, c):
    M = monig_fuse(G, V, A, B)
    C = consensus_fuse(G, V, A, B, c=c)
    Evar = B / (V * (A - 1))
    Q, gw, w, tau2 = heterogeneity(G, Evar, c)
    wstar = 1.0 / (c * Evar + tau2[:, None])
    Gs = np.sort(G, 1)
    wg = 1.0 / gvar
    gl, gv = gate_monig(G, V, A, B, ood, thr)
    return {"TCF": (C["loc"], C["ale"] + C["epi"]), "MoNIG": (M["loc"], M["ale"] + M["epi"]),
            "mean": (G.mean(1), None), "trimmed_mean": (Gs[:, 1:-1].mean(1), None), "huber": (huber(G), None),
            "DL_random_effects": ((wstar * G).sum(1) / wstar.sum(1), None), "gate_MoNIG": (gl, gv),
            "MoNIG_e2e": e2e, "gauss_IVW": ((wg * gmu).sum(1) / wg.sum(1), 1.0 / wg.sum(1))}, Q, M


def evaluate(Fv, Qv, yv, Ft, Qt, Mt, G, yt, regimes, faulty, seed, block=None):
    R = {"rmse": {}, "coverage90": {}, "width90": {}, "interval_score": {}}
    tau = float(np.quantile(Qv, 0.99))
    for nm in Ft:
        hw = conformal(Fv[nm][0], Fv[nm][1], yv, Ft[nm][0], Ft[nm][1])
        e = Ft[nm][0] - yt
        for rg, m in regimes.items():
            if not m.any():
                continue
            R["rmse"].setdefault(nm, {})[rg] = rmse(e[m])
            cov = np.abs(e[m]) <= hw[m]
            R["coverage90"].setdefault(nm, {})[rg] = float(cov.mean())
            R["width90"].setdefault(nm, {})[rg] = float(np.mean(2 * hw[m]))
            R["interval_score"].setdefault(nm, {})[rg] = float(np.mean(2 * hw[m] + (2 / 0.1) * np.maximum(0, np.abs(e[m]) - hw[m])))
        R["rmse"][nm]["all"] = rmse(e)
    R["flag"] = {"threshold": tau, **{rg: float((Qt[m] > tau).mean()) for rg, m in regimes.items() if m.any()}}
    fa = regimes["fault"]
    if fa.any() and faulty is not None:
        res = np.abs(G - np.median(G, 1)[:, None])[fa].ravel()
        trust = (Mt["nu_k"] / Mt["nu_k"].sum(1, keepdims=True))[fa].ravel()
        lab = faulty[fa].ravel()
        if lab.any() and (~lab).any():
            R["auroc_source_id"] = {"TCF_residual": float(roc_auc_score(lab, res)), "neg_MoNIG_trust": float(roc_auc_score(lab, -trust))}
        R["nu_faulty_over_healthy"] = float(np.median(Mt["nu_k"][fa][faulty[fa]]) / np.median(Mt["nu_k"][fa][~faulty[fa]]))
    # selective prediction: keep 80% of rows with the lowest uncertainty score
    for nm, score in (("TCF_Q", Qt), ("MoNIG_var", Ft["MoNIG"][1])):
        keep = score <= np.quantile(score, 0.8)
        R.setdefault("selective_rmse80", {})[nm] = rmse((Ft["TCF" if nm == "TCF_Q" else "MoNIG"][0] - yt)[keep])
    if block is not None:
        rng = np.random.default_rng(seed)
        days = np.unique(block[fa])
        best = min((n for n in Ft if n not in ("TCF", "MoNIG", "mean")), key=lambda n: R["rmse"][n]["fault"])
        d = []
        for _ in range(2000):
            pick = rng.choice(days, len(days))
            idx = np.concatenate([np.where(fa & (block == dd))[0] for dd in pick])
            d.append(rmse(Ft["TCF"][0][idx] - yt[idx]) - rmse(Ft[best][0][idx] - yt[idx]))
        R["dayblock_ci_TCF_minus_best"] = {"best": best, "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    return R


def train_all(Xtr, ytr, seed, epochs, batch):
    der = [r16.train(X, ytr, seed * 10 + k, epochs, batch) for k, X in enumerate(Xtr)]
    gs = [train_gauss(X, ytr, seed * 10 + k + 100, epochs, batch) for k, X in enumerate(Xtr)]
    e2e = train_e2e(Xtr, ytr, seed * 10 + 500, epochs, batch)
    return der, gs, e2e


def predict_all(models, Xs, yscale=(0.0, 1.0)):
    der, gs, e2e = models
    ym, ys = yscale
    G, V, A, B = r16.predict(der, Xs)
    gmu, gvar = pred_gauss(gs, Xs)
    eg, ev = pred_e2e(e2e, Xs)
    return (G * ys + ym, V, A, B * ys ** 2, gmu * ys + ym, gvar * ys ** 2, (eg * ys + ym, ev * ys ** 2))


def ood_score(Xs):
    return np.stack([np.abs(X).max(1) for X in Xs], 1)


# ---------------------------------------------------------------- datasets
def run_intel():
    tab0, target0, _ = r16.load_intel()
    import pandas as pd  # noqa: F811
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
    targets = list(json.loads((ROOT / "results/nel2_confirmatory/summary.json").read_text())["targets"])
    out = {}
    for t in targets:
        tab, sources = r17.build(df, locs, int(t))
        Vd = tab[[f"valid{k}" for k in range(K)]].astype(bool).to_numpy()
        tr = (tab["day"] < 7).to_numpy() & Vd.all(1)
        va = ((tab["day"] >= 7) & (tab["day"] < 9)).to_numpy() & Vd.all(1)
        te = (tab["day"] >= 9).to_numpy()
        feat = lambda k: tab[[f"temperature{k}", f"humidity{k}", f"light{k}"]].to_numpy(float)  # noqa: E731
        Xs = [(feat(k) - feat(k)[tr].mean(0)) / (feat(k)[tr].std(0) + 1e-9) for k in range(K)]
        y = tab["y"].to_numpy(float)
        nf = (~Vd).sum(1)[te]
        regimes = {"clean": nf == 0, "fault": (nf >= 1) & (nf <= 2)}
        faulty = ~Vd[te]
        block = tab["day"].to_numpy()[te]
        res = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            idx = np.where(tr)[0]
            if len(idx) > 5000:
                idx = rng.choice(idx, 5000, replace=False)
            models = train_all([X[idx] for X in Xs], y[idx], seed, 200, 512)
            thr = np.quantile(ood_score([X[va] for X in Xs]), 0.999, axis=0)
            Pv = predict_all(models, [X[va] for X in Xs])
            c = calibrate_c(Pv[0], Pv[3] / (Pv[1] * (Pv[2] - 1)))
            Fv, Qv, _ = fuse_all(*Pv[:4], Pv[4], Pv[5], Pv[6], ood_score([X[va] for X in Xs]), thr, c)
            Pt = predict_all(models, [X[te] for X in Xs])
            Ft, Qt, Mt = fuse_all(*Pt[:4], Pt[4], Pt[5], Pt[6], ood_score([X[te] for X in Xs]), thr, c)
            Mt["nu_k"] = Pt[1]
            R = evaluate(Fv, Qv, y[va], Ft, Qt, Mt, Pt[0], y[te], regimes, faulty, seed, block)
            R.update(seed=seed, c=c)
            res.append(R)
            print("intel", t, "seed", seed, {n: round(v["fault"], 2) for n, v in R["rmse"].items()}, flush=True)
        out[t] = {"sources": sources, "per_seed": res}
    return out


def run_bench(name, sd_floor=False):
    """sd_floor=True: non-preregistered sensitivity analysis (columns constant in the training split get sd = 1)."""
    X, y, groups, pid = r18.load(name)
    out = {ft: [] for ft in ("gross", "subtle", "swap")}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        tr, va, te = r18.split(len(y), pid, rng)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        if sd_floor:
            sd = np.where(sd < 1e-6, 1.0, sd)
        Z = (X - mu) / sd
        idx = np.where(tr)[0]
        if len(idx) > 10000:
            idx = rng.choice(idx, 10000, replace=False)
        ym, ys = y[idx].mean(), y[idx].std()
        yz = (y - ym) / ys
        models = train_all([Z[idx][:, g] for g in groups], yz[idx], seed, 100, 512)
        Xv = [Z[va][:, g] for g in groups]
        thr = np.quantile(ood_score(Xv), 0.999, axis=0)
        Pv = predict_all(models, Xv, (ym, ys))
        c = calibrate_c(Pv[0], Pv[3] / (Pv[1] * (Pv[2] - 1)))
        Fv, Qv, _ = fuse_all(*Pv[:4], Pv[4], Pv[5], Pv[6], ood_score(Xv), thr, c)
        Zt = Z[te]
        nt = len(Zt)
        regime = rng.integers(0, 3, nt)
        faulty = np.zeros((nt, K), bool)
        for i in np.where(regime > 0)[0]:
            faulty[i, rng.choice(K, regime[i], replace=False)] = True
        for ft in ("gross", "subtle", "swap"):
            frng = np.random.default_rng(seed * 100 + {"gross": 1, "subtle": 2, "swap": 3}[ft])
            Xs = []
            for k, g in enumerate(groups):
                Zk = Zt[:, g].copy()
                m = faulty[:, k]
                if ft == "gross":
                    Zk[m] = Zk[m] + 4.0 + frng.normal(0, 1, (m.sum(), len(g)))
                elif ft == "subtle":
                    Zk[m] = Zk[m] + 1.0 + frng.normal(0, 0.5, (m.sum(), len(g)))
                else:
                    Zk[m] = Zt[frng.integers(0, nt, m.sum())][:, g]
                Xs.append(Zk)
            Pt = predict_all(models, Xs, (ym, ys))
            Ft, Qt, Mt = fuse_all(*Pt[:4], Pt[4], Pt[5], Pt[6], ood_score(Xs), thr, c)
            Mt["nu_k"] = Pt[1]
            R = evaluate(Fv, Qv, y[va], Ft, Qt, Mt, Pt[0], y[te], {"clean": regime == 0, "fault": regime > 0}, faulty, seed)
            R.update(seed=seed, c=c)
            out[ft].append(R)
            print(name, ft, "seed", seed, {n: round(v["fault"], 2) for n, v in R["rmse"].items()}, flush=True)
    return out


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("intel", "all"):
        (OUT / "intel.json").write_text(json.dumps(run_intel(), indent=1))
    for name in ("superconductivity", "ctslices"):
        if which in (name, "all"):
            (OUT / f"{name}.json").write_text(json.dumps(run_bench(name), indent=1))
    if which == "ctslices_sdfloor":
        (OUT / "sensitivity_ctslices_sdfloor.json").write_text(json.dumps(run_bench("ctslices", sd_floor=True), indent=1))
