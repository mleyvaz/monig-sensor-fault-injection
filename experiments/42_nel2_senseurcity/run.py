"""Exp. 42 (second real dataset, SensEURCity Zagreb NO2). See PREREGISTRATION.md.
python run.py   (needs cache/ from prep.py; resumable per direction x seed)"""
import gc
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from nel.typed_fusion import monig_fuse  # noqa: E402

spec = importlib.util.spec_from_file_location("r16", ROOT / "experiments/16_nel2_typed_fusion/run.py")
r16 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r16)
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
UNITS = sorted(p.stem for p in (HERE / "cache").glob("*.npz"))
K = len(UNITS)
r16.K = K  # predict() in experiment 16 uses a module-level K


def load():
    return {u: dict(np.load(HERE / "cache" / f"{u}.npz")) for u in UNITS}


def huber(G, k=1.345, it=50):
    mu = np.median(G, 1)
    s = 1.4826 * np.median(np.abs(G - mu[:, None]), 1) + 1e-9
    for _ in range(it):
        r = (G - mu[:, None]) / s[:, None]
        w = np.minimum(1.0, k / np.maximum(np.abs(r), 1e-12))
        mu = (w * G).sum(1) / w.sum(1)
    return mu


def rmse(e):
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else float("nan")


def run(direction, seed, D):
    path = OUT / f"{direction}_seed{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    tr_ph, te_ph = (1, 2) if direction == "D1" else (2, 1)
    rng = np.random.default_rng(4200 + seed + (0 if direction == "D1" else 100))
    # target scale from all units' training rows (same reference series)
    ys = np.concatenate([D[u]["y"][(D[u]["phase"] == tr_ph)] for u in UNITS])
    ymu, ysd = float(ys.mean()), float(ys.std())
    models, stats, thr = [], [], []
    for k, u in enumerate(UNITS):
        d = D[u]
        ok = (d["phase"] == tr_ph) & ~d["anyflag"] & np.isfinite(d["X"]).all(1)
        idx = np.where(ok)[0]
        idx = idx[np.argsort(d["t"][idx])]
        n_va = int(0.2 * len(idx))
        va, tr = idx[-n_va:], idx[:-n_va]
        if len(tr) > 20000:
            tr = np.sort(rng.choice(tr, 20000, replace=False))
        mu, sd = d["X"][tr].mean(0), d["X"][tr].std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        stats.append((mu, sd))
        m = r16.train((d["X"][tr] - mu) / sd, (d["y"][tr] - ymu) / ysd, 1000 * seed + k + (0 if direction == "D1" else 500), 100, 256)
        models.append(m)
        thr.append(float(np.quantile(np.abs((d["X"][va] - mu) / sd).max(1), 0.999)))
        gc.collect()
    # test rows: minutes present for all units, no warm-up
    common = None
    for u in UNITS:
        d = D[u]
        ok = (d["phase"] == te_ph) & np.isfinite(d["X"]).all(1) & ~d["warm"]
        common = set(d["t"][ok]) if common is None else common & set(d["t"][ok])
    tt = np.array(sorted(common))
    Xs, F, OOD, Y = [], [], [], None
    for k, u in enumerate(UNITS):
        d = D[u]
        pos = {t: i for i, t in enumerate(d["t"])}
        ii = np.array([pos[t] for t in tt])
        mu, sd = stats[k]
        Z = (d["X"][ii] - mu) / sd
        Xs.append(Z)
        OOD.append(np.abs(Z).max(1))
        F.append(d["fault"][ii])
        if Y is None:
            Y = d["y"][ii].astype(float)
    F, OOD = np.column_stack(F), np.column_stack(OOD)
    G, V, A, B = r16.predict(models, Xs)
    G = G * ysd + ymu
    B = B * ysd ** 2
    keep = OOD <= np.array(thr)[None, :]
    keep[~keep.any(1)] = True
    M = monig_fuse(G, V, A, B)
    Vg, Gg = np.where(keep, V, 0.0), np.where(keep, G, 0.0)
    gate_monig = (Vg * Gg).sum(1) / Vg.sum(1)
    Gs = np.sort(G, 1)
    preds = {"MoNIG": M["loc"], "mean": G.mean(1), "median": np.median(G, 1), "gate_MoNIG": gate_monig,
             "gate_median": np.nanmedian(np.where(keep, G, np.nan), 1), "trimmed_mean": Gs[:, 2:-2].mean(1),
             "huber": huber(G)}
    nf = F.sum(1)
    reg = {"clean": nf == 0, "fault": (nf >= 1) & (nf <= 6), "majority": nf >= 7}
    R = {"direction": direction, "seed": seed, "units": UNITS, "n_test": int(len(tt)),
         "n": {k: int(v.sum()) for k, v in reg.items()},
         "faulty_per_fault_row": {str(i): int((nf[reg["fault"]] == i).sum()) for i in range(1, 7)},
         "rmse": {m: {g: rmse(p[r] - Y[r]) for g, r in reg.items()} for m, p in preds.items()}}
    fa = reg["fault"]
    if fa.any():
        lab = F[fa].ravel()
        R["nu_ratio"] = float(np.median(V[fa][F[fa]]) / np.median(V[fa][~F[fa]]))
        med = np.median(G, 1, keepdims=True)
        R["auroc"] = {"dist_median": float(roc_auc_score(lab, np.abs(G - med)[fa].ravel())),
                      "neg_monig_trust": float(roc_auc_score(lab, (-V / V.sum(1, keepdims=True))[fa].ravel())),
                      "gate_score": float(roc_auc_score(lab, OOD[fa].ravel()))}
        err = np.abs(G - Y[:, None])
        R["abs_err_faulty_vs_healthy"] = [float(np.median(err[fa][F[fa]])), float(np.median(err[fa][~F[fa]]))]
        R["gate_hit"] = {"faulty": float((~keep[fa][F[fa]]).mean()), "healthy": float((~keep[fa][~F[fa]]).mean())}
    path.write_text(json.dumps(R, indent=1))
    print(direction, seed, R["n"], R.get("nu_ratio"), {m: round(R["rmse"][m]["fault"], 2) for m in preds}, flush=True)
    return R


if __name__ == "__main__":
    D = load()
    res = [run(d, s, D) for d in ("D1", "D2") for s in (0, 1, 2)]
    S = {}
    for d in ("D1", "D2"):
        rs = [r for r in res if r["direction"] == d]
        md = lambda f: float(np.median([f(r) for r in rs]))  # noqa: E731
        enough = min(r["n"]["fault"] for r in rs) >= 100
        S[d] = {"n_fault_rows": [r["n"]["fault"] for r in rs], "enough": enough,
                "nu_ratio": md(lambda r: r.get("nu_ratio", np.nan)),
                "rmse_fault": {m: md(lambda r, m=m: r["rmse"][m]["fault"]) for m in rs[0]["rmse"]},
                "rmse_clean": {m: md(lambda r, m=m: r["rmse"][m]["clean"]) for m in rs[0]["rmse"]},
                "auroc": {k: md(lambda r, k=k: r["auroc"][k]) for k in rs[0].get("auroc", {})}}
        S[d]["H1"] = S[d]["nu_ratio"] > 1
        S[d]["H2"] = S[d]["rmse_fault"]["gate_median"] < S[d]["rmse_fault"]["MoNIG"]
        S[d]["H3"] = S[d]["auroc"].get("dist_median", 0) > S[d]["auroc"].get("neg_monig_trust", 1)
    dirs = [d for d in ("D1", "D2") if S[d]["enough"]] or ["D1", "D2"]
    S["verdict"] = {h: all(S[d][h] for d in dirs) for h in ("H1", "H2", "H3")}
    S["directions_judged"] = dirs
    (OUT / "summary.json").write_text(json.dumps(S, indent=1))
    print(json.dumps(S["verdict"]), dirs)
