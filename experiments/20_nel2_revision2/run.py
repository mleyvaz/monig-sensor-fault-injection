"""Experiment 20 (second NEL-2 revision study). See PREREGISTRATION.md.
python run.py [attribution|intel|superconductivity|ctslices|all]
Results are written per cell to results/nel2_revision2/ and existing cells are skipped (resumable)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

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
r19 = _load("r19", ROOT / "experiments/19_nel2_revision/run.py")
K = 5
SMOKE = bool(int(__import__("os").environ.get("SMOKE", "0")))  # quick functional test, separate output folder
OUT = ROOT / "results" / ("nel2_revision2_smoke" if SMOKE else "nel2_revision2")
OUT.mkdir(parents=True, exist_ok=True)
rmse = r16.rmse


def standardise(X, tr):
    mu, sd = X[tr].mean(0), X[tr].std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return (X - mu) / sd


def fuse20(P, ood, thr, c):
    """Experiment 19 methods plus gate + median, Gaussian mean and Gaussian median."""
    G, V, A, B, gmu, gvar, e2e = P
    F, Q, M = r19.fuse_all(G, V, A, B, gmu, gvar, e2e, ood, thr, c)
    keep = ood <= thr[None, :]
    keep[~keep.any(1)] = True
    F["gate_median"] = (np.nanmedian(np.where(keep, G, np.nan), 1), None)
    F["gauss_mean"] = (gmu.mean(1), None)
    F["gauss_median"] = (np.median(gmu, 1), None)
    return F, Q, M


def boot_diff(e1, e2, rng, block=None, n=1000):
    if block is None:
        idx = [rng.integers(0, len(e1), len(e1)) for _ in range(n)]
    else:
        days = np.unique(block)
        where = {d: np.where(block == d)[0] for d in days}
        idx = [np.concatenate([where[d] for d in rng.choice(days, len(days))]) for _ in range(n)]
    d = [rmse(e1[i]) - rmse(e2[i]) for i in idx]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def evaluate(Fv, Qv, yv, Ft, Qt, P, ood, yt, regimes, faulty, seed, block=None):
    G, V, A, B, gmu, gvar, _ = P
    R = {"rmse": {}, "coverage90": {}, "width90": {}, "interval_score": {}, "n": {k: int(m.sum()) for k, m in regimes.items()}}
    tau = float(np.quantile(Qv, 0.99))
    for nm in Ft:
        hw = r19.conformal(Fv[nm][0], Fv[nm][1], yv, Ft[nm][0], Ft[nm][1])
        e = Ft[nm][0] - yt
        R["rmse"].setdefault(nm, {})["all"] = rmse(e)
        for rg, m in regimes.items():
            if not m.any():
                continue
            R["rmse"][nm][rg] = rmse(e[m])
            R["coverage90"].setdefault(nm, {})[rg] = float(np.mean(np.abs(e[m]) <= hw[m]))
            R["width90"].setdefault(nm, {})[rg] = float(np.mean(2 * hw[m]))
            R["interval_score"].setdefault(nm, {})[rg] = float(np.mean(2 * hw[m] + 20 * np.maximum(0, np.abs(e[m]) - hw[m])))
    R["flag"] = {"threshold": tau, **{rg: float((Qt[m] > tau).mean()) for rg, m in regimes.items() if m.any()}}
    fa = regimes["fault"]
    # faulty-source identification
    if fa.any() and faulty is not None:
        lab = faulty[fa].ravel()
        med = np.median(G, 1, keepdims=True)
        hub = r19.huber(G)[:, None]
        mad = 1.4826 * np.median(np.abs(G - med), 1, keepdims=True) + 1e-9
        M = monig_fuse(G, V, A, B)
        scores = {"dist_median": np.abs(G - med), "monig_disagreement_share": V * (G - M["loc"][:, None]) ** 2,
                  "dist_huber": np.abs(G - hub) / mad, "gate_score": ood, "gauss_variance": gvar,
                  "neg_monig_trust": -V / V.sum(1, keepdims=True)}
        if lab.any() and (~lab).any():
            R["auroc_source_id"] = {k: float(roc_auc_score(lab, s[fa].ravel())) for k, s in scores.items()}
        R["nu_faulty_over_healthy"] = float(np.median(V[fa][faulty[fa]]) / np.median(V[fa][~faulty[fa]]))
        R["gvar_faulty_over_healthy"] = float(np.median(gvar[fa][faulty[fa]]) / np.median(gvar[fa][~faulty[fa]]))
    # selective prediction at 80%
    for nm, score, meth in (("TCF_Q", Qt, "TCF"), ("MoNIG_var", Ft["MoNIG"][1], "MoNIG"), ("gauss_IVW_var", Ft["gauss_IVW"][1], "gauss_IVW")):
        keep = score <= np.quantile(score, 0.8)
        R.setdefault("selective_rmse80", {})[nm] = rmse((Ft[meth][0] - yt)[keep])
    # paired bootstrap on fault rows against the best alternative
    rng = np.random.default_rng(seed + 7)
    best = min((n for n in Ft if n != "TCF"), key=lambda n: R["rmse"][n].get("fault", np.inf))
    R["boot_TCF_minus_best"] = {"best": best, "ci": boot_diff((Ft["TCF"][0] - yt)[fa], (Ft[best][0] - yt)[fa], rng,
                                                              None if block is None else block[fa])}
    R["boot_TCF_minus_MoNIG"] = boot_diff((Ft["TCF"][0] - yt)[fa], (Ft["MoNIG"][0] - yt)[fa], rng,
                                          None if block is None else block[fa])
    R["boot_TCF_minus_gate_MoNIG"] = boot_diff((Ft["TCF"][0] - yt)[fa], (Ft["gate_MoNIG"][0] - yt)[fa], rng,
                                               None if block is None else block[fa])
    return R


def fit_and_fuse(Xtr, ytr, Xva, yva, Xte, seed, epochs, yscale=(0.0, 1.0)):
    epochs = 2 if SMOKE else epochs
    models = r19.train_all(Xtr, ytr, seed, epochs, 512)
    thr = np.quantile(r19.ood_score(Xva), 0.999, axis=0)
    Pv = r19.predict_all(models, Xva, yscale)
    c = calibrate_c(Pv[0], Pv[3] / (Pv[1] * (Pv[2] - 1)))
    Fv, Qv, _ = fuse20(Pv, r19.ood_score(Xva), thr, c)
    return models, thr, c, Fv, Qv


# ---------------------------------------------------------------- attribution (synthetic 2x2)
def run_attribution():
    path = OUT / "attribution.json"
    if path.exists():
        return
    f = lambda x: np.sin(3 * x) + 0.3 * x  # noqa: E731
    sig = lambda x: np.where(x >= 0.8, 0.8, 0.15)  # noqa: E731
    res = []
    for seed in range(5):
        rng = np.random.default_rng(1000 + seed)
        xtr = rng.uniform(-2, 2, 4000)
        ytr = f(xtr) + rng.normal(0, 1, len(xtr)) * sig(xtr)
        models = [r16.train((xtr + rng.normal(0, 0.05, len(xtr)))[:, None], ytr, seed * 10 + k, 300, 256) for k in range(K)]
        xc = rng.uniform(-2, 0.6, 500)
        Gc, Vc, Ac, Bc = r16.predict(models, [(xc + rng.normal(0, 0.05, len(xc)))[:, None] for _ in range(K)])
        c = calibrate_c(Gc, Bc / (Vc * (Ac - 1)))

        def design():
            x, lab = [], []
            for i, (lo, hi, conf) in enumerate(((-2, 0.6, 0), (1.0, 2.0, 0), (-2, 0.6, 1), (1.0, 2.0, 1))):
                x.append(rng.uniform(lo, hi, 500))
                lab += [i] * 500
            x, lab = np.concatenate(x), np.array(lab)
            Xs = []
            for k in range(K):
                xk = x + rng.normal(0, 0.05, len(x))
                if k >= 3:
                    xk = np.where(lab >= 2, xk + 1.2, xk)
                Xs.append(xk[:, None])
            G, V, A, B = r16.predict(models, Xs)
            M = monig_fuse(G, V, A, B)
            C = consensus_fuse(G, V, A, B, c=c)
            Q, *_ = heterogeneity(G, B / (V * (A - 1)), c)
            fused = np.column_stack([np.log(M["ale"]), np.log(M["epi"])])
            typed = np.column_stack([np.log(C["ale"]), np.log(C["epi"]), np.log1p(Q)])
            return fused, typed, lab

        fv, tv, lv = design()
        ft, tt, lt = design()
        R = {"seed": seed, "c": c}
        for nm, (Xv, Xt) in {"fused_MoNIG": (fv, ft), "typed_report": (tv, tt)}.items():
            clf = LogisticRegression(max_iter=2000).fit(Xv, lv)
            R[nm] = float(balanced_accuracy_score(lt, clf.predict(Xt)))
        res.append(R)
        print("attribution seed", seed, R, flush=True)
    path.write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------- Intel (rolling origins)
ORIGINS = [(7, 9), (10, 12), (13, 15)]  # (first validation day, first test day); training = days before validation


def run_intel():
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
    for t in targets:
        tab, sources = r17.build(df, locs, int(t))
        Vd = tab[[f"valid{k}" for k in range(K)]].astype(bool).to_numpy()
        T = tab[[f"temperature{k}" for k in range(K)]].to_numpy(float)
        feat = lambda k: tab[[f"temperature{k}", f"humidity{k}", f"light{k}"]].to_numpy(float)  # noqa: E731
        y = tab["y"].to_numpy(float)
        day = tab["day"].to_numpy()
        for o, (dv, dt) in enumerate(ORIGINS):
            path = OUT / f"intel_{t}_o{o}.json"
            if path.exists():
                continue
            tr = (day < dv) & Vd.all(1)
            va = (day >= dv) & (day < dt) & Vd.all(1)
            te = day >= dt
            Xs = [standardise(feat(k), tr) for k in range(K)]
            nf = (~Vd).sum(1)[te]
            faulty = ~Vd[te]
            inrange = ((T[te] >= 5) & (T[te] <= 50))
            regimes = {"clean": nf == 0, "fault": (nf >= 1) & (nf <= 2), "majority": nf >= 3,
                       "inrange_fault": (nf >= 1) & (nf <= 2) & np.all(inrange | ~faulty, 1)}
            res = []
            for seed in (0, 1, 2):
                rng = np.random.default_rng(seed)
                idx = np.where(tr)[0]
                if len(idx) > 5000:
                    idx = rng.choice(idx, 5000, replace=False)
                models, thr, c, Fv, Qv = fit_and_fuse([X[idx] for X in Xs], y[idx], [X[va] for X in Xs], y[va], None, seed, 200)
                Xt = [X[te] for X in Xs]
                Pt = r19.predict_all(models, Xt)
                ood = r19.ood_score(Xt)
                Ft, Qt, _ = fuse20(Pt, ood, thr, c)
                R = evaluate(Fv, Qv, y[va], Ft, Qt, Pt, ood, y[te], regimes, faulty, seed, day[te])
                R.update(seed=seed, c=c)
                res.append(R)
                print("intel", t, "origin", o, "seed", seed, {n: round(v.get("fault", np.nan), 2) for n, v in R["rmse"].items()}, flush=True)
            path.write_text(json.dumps({"sources": sources, "origin": [dv, dt], "per_seed": res}, indent=1))


# ---------------------------------------------------------------- benchmarks
def run_bench(name):
    X, y, groups, pid = r18.load(name)
    for seed in range(5):
        path = OUT / f"{name}_seed{seed}.json"
        if path.exists():
            continue
        rng = np.random.default_rng(seed)
        tr, va, te = r18.split(len(y), pid, rng)
        Z = standardise(X, tr)
        idx = np.where(tr)[0]
        if len(idx) > 10000:
            idx = rng.choice(idx, 10000, replace=False)
        ym, ys = y[idx].mean(), y[idx].std()
        yz = (y - ym) / ys
        Xv = [Z[va][:, g] for g in groups]
        models, thr, c, Fv, Qv = fit_and_fuse([Z[idx][:, g] for g in groups], yz[idx], Xv, y[va], None, seed, 100, (ym, ys))
        Zt = Z[te]
        nt = len(Zt)
        regime = rng.integers(0, 4, nt)
        faulty = np.zeros((nt, K), bool)
        for i in np.where(regime > 0)[0]:
            faulty[i, rng.choice(K, regime[i], replace=False)] = True
        out = {}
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
            Pt = r19.predict_all(models, Xs, (ym, ys))
            ood = r19.ood_score(Xs)
            Ft, Qt, M = fuse20(Pt, ood, thr, c)
            regimes = {"clean": regime == 0, "fault": (regime == 1) | (regime == 2), "fault1": regime == 1,
                       "fault2": regime == 2, "majority": regime == 3}
            R = evaluate(Fv, Qv, y[va], Ft, Qt, Pt, ood, y[te], regimes, faulty, seed)
            C = consensus_fuse(*Pt[:4], c=c)
            fa, cl = regimes["fault"], regimes["clean"]
            R["ale_ratio"] = {"TCF": float(C["ale"][fa].mean() / C["ale"][cl].mean()),
                              "MoNIG": float(M["ale"][fa].mean() / M["ale"][cl].mean())}
            R.update(seed=seed, c=c)
            out[ft] = R
            print(name, ft, "seed", seed, {n: round(v.get("fault", np.nan), 2) for n, v in R["rmse"].items()}, flush=True)
        path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("attribution", "all"):
        run_attribution()
    if which in ("intel", "all"):
        run_intel()
    for name in ("superconductivity", "ctslices"):
        if which in (name, "all"):
            run_bench(name)
