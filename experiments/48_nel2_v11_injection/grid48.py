"""Amendment 4.3: discretisation diagnostics of the belief-function implementation (bf.py) on the exp. 48b dumps.
Rows: every uninjected window, and every cell of single-source step m = 10 and majority step m = 5 (full NIG dumped).
python grid48.py  ->  results/48b/grid48.json, results/48b/GRID48.md"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):  # memory: one BLAS thread
    os.environ.setdefault(_v, "1")
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, ndtr

import bf

R = Path(__file__).resolve().parent / "results" / "48b"
NBS = (256, 1024, 4096)


def masses(G, s, nb, recentre):
    """bf.bayes_masses with an optional recentred frame [med - R, med + R], R = max|G - med| + 4 max s."""
    if recentre:
        med = np.median(G, 1)
        Rr = np.abs(G - med[:, None]).max(1) + 4 * s.max(1)
        lo, hi = med - Rr, med + Rr
    else:
        lo, hi = (G - 4 * s).min(1), (G + 4 * s).max(1)
    edges = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, nb + 1)[None, :]
    c = 0.5 * (edges[:, 1:] + edges[:, :-1])
    w = (hi - lo) / nb
    z = (edges[:, None, :] - G[:, :, None]) / s[:, :, None]
    P = np.diff(ndtr(z), axis=2)
    zc = (c[:, None, :] - G[:, :, None]) / s[:, :, None]
    approx = -0.5 * zc ** 2 - 0.5 * np.log(2 * np.pi) + np.log(w[:, None, None] / s[:, :, None])
    with np.errstate(divide="ignore"):
        logP = np.where(P > 1e-250, np.log(np.maximum(P, 1e-300)), approx)
    logP -= logsumexp(logP, axis=2, keepdims=True)
    return c, logP


def dempster_diag(G, s, nb, recentre, chunk):
    est, lognorm, maxmass, nsupp = (np.empty(len(G)) for _ in range(4))
    for i in range(0, len(G), chunk):
        sl = slice(i, i + chunk)
        c, logP = masses(G[sl], s[sl], nb, recentre)
        lm = logP.sum(1)
        est[sl] = bf.dempster(c, logP)
        ln = logsumexp(lm, axis=1)
        lognorm[sl] = ln
        maxmass[sl] = np.exp(lm.max(1) - ln)
        nsupp[sl] = (lm >= lm.max(1, keepdims=True) - 700).sum(1)
    return est, lognorm, maxmass, nsupp


def main(pattern="*_rows.npz", parts_only=False):
    """parts_only: compute the files matching `pattern` and save one part per file (results/48b/grid_parts/);
    merge(): build grid48.json from the parts. Same computation as one pass; split only to bound memory."""
    out = {}
    for f in sorted(R.glob(pattern)):
        system = "Intel" if f.name.startswith("intel") else "SensEURCity"
        info = json.loads((R / f.name.replace("_rows.npz", ".json")).read_text())["info"]
        scales = {r["run"]: np.array(r["scale_test"]) for r in info["runs"] if r.get("scale_test") is not None}
        Z = np.load(f)
        keys = Z["keys"]
        for i, key in enumerate(keys):
            if f"{i}/V" not in Z.files:
                continue
            run, win, *rest = key.split("|")
            setting = "base" if rest == ["base"] else f"{rest[0]}_{rest[1]}"
            G, V, A, B, y = Z[f"{i}/Gd"], Z[f"{i}/V"], Z[f"{i}/A"], Z[f"{i}/B"], Z[f"{i}/y"].astype(float)
            s = bf.predictive_sd(V, A, B)
            pw = (G / s ** 2).sum(1) / (1 / s ** 2).sum(1)
            chunk = max(4, 2 ** 22 // (G.shape[1] * 4096))
            rec = dict(system=system, run=run, win=win, setting=setting, units=rest[2] if len(rest) > 2 else "",
                       rmse_pw=float(np.sqrt(np.mean((pw - y) ** 2))), rmse_median=float(np.sqrt(np.mean((np.median(G, 1) - y) ** 2))),
                       s_min=float(s.min()), s_max=float(s.max()))
            for nb in NBS:
                for rc in (False, True):
                    if rc and nb == 1024:
                        continue
                    e, ln, mm, ns = dempster_diag(G, s, nb, rc, chunk)
                    tag = f"{nb}{'r' if rc else ''}"
                    rec[f"rmse_{tag}"] = float(np.sqrt(np.mean((e - y) ** 2)))
                    rec[f"dev_pw_{tag}"] = np.abs(e - pw).tolist() if tag == "256" else float(np.quantile(np.abs(e - pw), 0.95))
                    if tag == "256":
                        rec.update(lognorm_min=float(ln.min()), maxmass_med=float(np.median(mm)),
                                   share_maxmass_gt_0999=float(np.mean(mm > 0.999)), nsupp_med=float(np.median(ns)))
            c, logP = bf.bayes_masses(G, V, A, B)
            _, bad = bf.dempster_discounted(c, logP, bf.agree_rates(G, scales[run]))
            rec["agree_singleton_zero"] = int(bad.sum())
            rec["n_rows"] = len(y)
            out.setdefault(system, []).append(rec)
        print(f.name, "done", flush=True)
        if parts_only:
            (R / "grid_parts").mkdir(exist_ok=True)
            (R / "grid_parts" / f.name.replace("_rows.npz", ".json")).write_text(json.dumps(
                {k: [r for r in v] for k, v in out.items()}))
            out = {}
    if parts_only:
        return
    summarize(out)


def merge():
    out = {}
    for f in sorted((R / "grid_parts").glob("*.json")):
        for system, recs in json.loads(f.read_text()).items():
            out.setdefault(system, []).extend(recs)
    summarize(out)


def summarize(out):
    S = {}
    for system, recs in out.items():
        for setting in sorted({r["setting"] for r in recs}):
            rs = [r for r in recs if r["setting"] == setting]
            rel = np.array([abs(r["rmse_256"] - r["rmse_4096"]) / max(r["rmse_4096"], 1e-12) for r in rs])
            dev = np.concatenate([np.array(r["dev_pw_256"]) for r in rs])
            ref = np.mean([r["rmse_median"] for r in recs if r["setting"] == "base"])
            S[f"{system}|{setting}"] = dict(
                cells=len(rs), share_cells_rel_le_5pct=float(np.mean(rel <= 0.05)), rel_max=float(rel.max()),
                share_rows_dev_pw_le=float(np.mean(dev <= 0.05 * ref)), tol=0.05 * ref,
                dev_pw_p95=float(np.quantile(dev, 0.95)), dev_pw_max=float(dev.max()),
                rmse_256=float(np.mean([r["rmse_256"] for r in rs])), rmse_4096=float(np.mean([r["rmse_4096"] for r in rs])),
                rmse_256r=float(np.mean([r["rmse_256r"] for r in rs])), rmse_4096r=float(np.mean([r["rmse_4096r"] for r in rs])),
                rmse_pw=float(np.mean([r["rmse_pw"] for r in rs])), rmse_median=float(np.mean([r["rmse_median"] for r in rs])),
                share_rows_maxmass_gt_0999=float(np.average([r["share_maxmass_gt_0999"] for r in rs], weights=[r["n_rows"] for r in rs])),
                agree_singleton_zero_rows=int(sum(r["agree_singleton_zero"] for r in rs)),
                rows=int(sum(r["n_rows"] for r in rs)))
            S[f"{system}|{setting}"]["adequate"] = bool(S[f"{system}|{setting}"]["share_cells_rel_le_5pct"] >= 0.95
                                                         and S[f"{system}|{setting}"]["share_rows_dev_pw_le"] >= 0.95)
    for recs in out.values():
        for r in recs:
            r["dev_pw_256_p95"] = float(np.quantile(r.pop("dev_pw_256"), 0.95))
    (R / "grid48.json").write_text(json.dumps({"summary": S, "cells": out}))
    lines = ["# Amendment 4.3: discretisation diagnostics (DS_dempster on self-reported-variance masses)", "",
             "| system / setting | cells | RMSE 256 | 4096 | 256 recentred | 4096 recentred | analytic PW | median | cells |RMSE256-4096|<=5% | rows |dev PW|<=tol | max-bin mass>0.999 | adequate |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in S.items():
        lines.append(f"| {k} | {v['cells']} | {v['rmse_256']:.2f} | {v['rmse_4096']:.2f} | {v['rmse_256r']:.2f} | {v['rmse_4096r']:.2f} | "
                     f"{v['rmse_pw']:.2f} | {v['rmse_median']:.2f} | {v['share_cells_rel_le_5pct']:.3f} | {v['share_rows_dev_pw_le']:.3f} | "
                     f"{v['share_rows_maxmass_gt_0999']:.3f} | {v['adequate']} |")
    (R / "GRID48.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["part"]:
        main(sys.argv[2], parts_only=True)
    elif sys.argv[1:2] == ["merge"]:
        merge()
    else:
        main(*sys.argv[1:])
