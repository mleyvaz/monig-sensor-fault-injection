"""Exp. 46, addendum 1 (plan in README.md, committed before this script ran). Uses only results/rows/*.npz.
Writes results/addendum.json and results/compact/*.npz.   python addendum.py
Deviation from the plan, item 3: the clean validation residuals were not saved by the reruns, so the half-widths at the
nominal levels 0.90 and 0.99 cannot be recomputed; the sensitivity uses h_k x 0.5 and h_k x 2 instead."""
import json
from pathlib import Path

import numpy as np

from analyze import episodes, met
from common import brooks_iyengar

HERE = Path(__file__).resolve().parent
ROWS = HERE / "results/rows"
CMP = HERE / "results/compact"
CMP.mkdir(exist_ok=True)
PAIRS = [("gate_median", "MoNIG"), ("gate_median", "median"), ("gate_median", "MoNIG_full"), ("gate_median", "brooks_iyengar")]


def bi_diag(G, h, y, faulty, rows_fault, rows_clean):
    n, K = G.shape
    need = K - (int(np.ceil(K / 2)) - 1)
    lo, hi = G - h[None, :], G + h[None, :]
    fb = np.zeros(n, bool)
    for i in range(n):
        pts = np.concatenate([lo[i], hi[i]])
        typ = np.concatenate([np.ones(K), -np.ones(K)])
        o = np.lexsort((-typ, pts))
        fb[i] = np.cumsum(typ[o])[:-1].max() < need
    cov = (np.abs(G - y[:, None]) <= h[None, :])
    return {"fallback_clean": float(fb[rows_clean].mean()), "fallback_fault": float(fb[rows_fault].mean()),
            "coverage_healthy_clean": float(cov[rows_clean].mean()),
            "coverage_healthy_fault_rows": float(cov[rows_fault][~faulty[rows_fault]].mean()),
            "coverage_faulty": float(cov[rows_fault][faulty[rows_fault]].mean())}


def bi_sens(G, h, y, rows):
    out = {}
    for s in (0.5, 2.0):
        e = np.abs(brooks_iyengar(G[rows], h * s) - y[rows])
        out[f"x{s}"] = {"rmse": float(np.sqrt(np.mean(e ** 2))), "medae": float(np.median(e))}
    return out


def pooled_diff(E, a, b, m):
    return met(E[a])[m] - met(E[b])[m]


out = {"s8": {}, "intel": {}}
# ------------------------------------------------------------------ SensEURCity
for direction in ("D1", "D2"):
    Es, eps, per = {}, [], {}
    for s in (0, 1, 2):
        d = np.load(ROWS / f"s8_{direction}_seed{s}.npz", allow_pickle=True)
        y, F, G, t = d["y"], d["F"], d["G"], d["t"]
        nf = F.sum(1)
        fr, clean = (nf >= 1) & (nf <= 6), nf == 0
        ep = episodes(t, fr)
        preds = {k[5:]: d[k] for k in d.files if k.startswith("pred_")}
        E = {m: np.abs(v - y)[fr] for m, v in preds.items()}
        for m, e in E.items():
            Es.setdefault(m, []).append(e)
        eps.append(ep[fr])
        np.savez_compressed(CMP / f"s8_{direction}_seed{s}.npz", episode=ep[fr].astype(np.int32),
                            **{m: e.astype(np.float32) for m, e in E.items()})
        rf, rc = np.where(fr)[0], np.where(clean)[0]
        per[f"seed{s}"] = {"bi": bi_diag(G, d["hw"], y, F, rf, rc), "bi_sensitivity_fault": bi_sens(G, d["hw"], y, rf)}
    E = {m: np.concatenate(v) for m, v in Es.items()}
    ep = np.concatenate(eps)
    ids, cnt = np.unique(ep, return_counts=True)
    big = ids[np.argmax(cnt)]
    keep = ep != big
    R = {"n_episodes": int(len(ids)), "largest_episode_share": float(cnt.max() / cnt.sum()), "pairs": {}}
    for a, b in PAIRS:
        for m in ("rmse", "medae"):
            full = pooled_diff(E, a, b, m)
            wo = pooled_diff({k: v[keep] for k, v in E.items()}, a, b, m)
            loo = np.array([pooled_diff({k: v[ep != c] for k, v in E.items()}, a, b, m) for c in ids])
            jse = float(np.sqrt((len(ids) - 1) / len(ids) * np.sum((loo - loo.mean()) ** 2)))
            epw = float(np.mean([E[a][ep == c].mean() - E[b][ep == c].mean() for c in ids]))
            R["pairs"][f"{a}-{b}-{m}"] = {"pooled": full, "without_largest_episode": wo, "loo_min": float(loo.min()),
                                          "loo_max": float(loo.max()), "jackknife_se": jse,
                                          "episode_weighted_mean_abs_diff": epw,
                                          "row_weighted_mean_abs_diff": float(E[a].mean() - E[b].mean())}
    R["per_seed"] = per
    out["s8"][direction] = R
# ------------------------------------------------------------------ Intel (Brooks-Iyengar-style diagnostics, compact files)
for p in sorted(ROWS.glob("intel_*_seed*.npz")):
    d = np.load(p, allow_pickle=True)
    y, G, faulty = d["y"], d["G"], d["faulty"]
    fa, clean, inr = d["reg_fault"], d["reg_clean"], d["reg_inrange_fault"]
    preds = {k[5:]: d[k] for k in d.files if k.startswith("pred_")}
    np.savez_compressed(CMP / f"{p.stem}.npz", day=d["day"][fa].astype(np.int32), inrange=inr[fa],
                        **{m: np.abs(v - y)[fa].astype(np.float32) for m, v in preds.items()})
    rf, rc = np.where(fa)[0], np.where(clean)[0]
    out["intel"][p.stem[6:]] = {"bi": bi_diag(G, d["hw"], y, faulty, rf, rc), "bi_sensitivity_fault": bi_sens(G, d["hw"], y, rf)}
(HERE / "results/addendum.json").write_text(json.dumps(out, indent=1))
print("written results/addendum.json")
