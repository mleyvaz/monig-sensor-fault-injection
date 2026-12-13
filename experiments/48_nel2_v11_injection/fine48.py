"""Amendment 5: recompute every belief-function rule on the corrected frame from the 48b/48c per-row dumps, with the
pre-specified validation: (a) DS_dempster_fine vs closed form on every row; (b) refine x4 on 5 % of cells.
python fine48.py b|c [file-stem ...]  ->  results/48<b|c>/fine_<stem>.json"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):  # memory: one BLAS thread
    os.environ.setdefault(_v, "1")
import json
import sys
from pathlib import Path

import numpy as np

import bf_fast
import bf_fine

bf_fine.RULES = bf_fast.rules  # amendment 5 execution note: compiled rules, stable upper-tail bin masses

HERE = Path(__file__).resolve().parent


def nig(Z, i):
    if f"{i}/V" in Z.files:
        return Z[f"{i}/Gd"], Z[f"{i}/V"], Z[f"{i}/A"], Z[f"{i}/B"]
    return (Z[f"{i}/G"].astype(float), Z[f"{i}/V32"].astype(float), Z[f"{i}/A32"].astype(float),
            Z[f"{i}/B32"].astype(float))


def summ(pred, y, flags, tau):
    out = {}
    for k, v in pred.items():
        e = np.abs(v - y)
        above = e > tau
        run = best = 0
        for a in above:
            run = run + 1 if a else 0
            best = max(best, run)
        bad = flags.get(k, np.zeros(len(y), bool)) | ~np.isfinite(v)
        out[k] = dict(rmse=float(np.sqrt(np.mean(e ** 2))), medae=float(np.median(e)), p95=float(np.quantile(e, 0.95)),
                      max=float(e.max()), valid=float(1 - bad.mean()), within_tau=float(1 - above.mean()),
                      longest_above_tau=int(best))
    return out


def main(mode, stems):
    folder = HERE / "results" / ("48b" if mode == "b" else "48c")
    stems = stems or [p.name[:-9] for p in sorted(folder.glob("*_rows.npz"))]
    for stem in stems:
        path = folder / f"fine_{stem}.json"
        if path.exists():
            continue
        info = json.loads((folder / f"{stem}.json").read_text())["info"]
        runs = {r["run"]: r for r in info["runs"] if r.get("hw") is not None}
        Z = np.load(folder / f"{stem}_rows.npz")
        keys = list(Z["keys"])
        rng = np.random.default_rng(4850)
        check = rng.random(len(keys)) < 0.05
        cells, dev_a, dev_f, conv_b, frames = {}, [], [], [], []
        for i, key in enumerate(keys):
            if f"{i}/V" not in Z.files and f"{i}/V32" not in Z.files:
                raise SystemExit(f"{stem}: no NIG dump for {key} (re-run 48b with NIG_ALL)")
            run = key.split("|")[0]
            R = runs[run]
            hw, sc, sv = (np.array(R[k]) for k in ("hw", "scale_test", "scale_val"))
            G, V, A, B = nig(Z, i)
            y = Z[f"{i}/y"].astype(float)
            fr = ("fix", "cw") if mode == "c" else ("self", "fix", "cw")  # 48c: rules of the confirmation only
            pred, flags, finfo = bf_fine.all_fine(G, V, A, B, hw, sc, sv, frames=fr)
            frames.append(finfo)
            tau = float(np.median(hw))
            cells[key] = summ(pred, y, flags, tau)
            if "DS_dempster_fine" in pred:
                dev_a.append(np.abs(pred["DS_dempster_fine"] - pred["DS_dempster_exact"]))
            dev_f.append(np.abs(pred["DSfix_dempster_fine"] - pred["DSfix_dempster_exact"]))
            if check[i]:
                p4, _, _ = bf_fine.all_fine(G, V, A, B, hw, sc, sv, refine=4, frames=fr)
                conv_b.append({k: (float(np.sqrt(np.mean((pred[k] - y) ** 2))), float(np.sqrt(np.mean((p4[k] - y) ** 2))))
                               for k in pred if k.endswith("_fine")})
            if i % 500 == 0:
                print(stem, i, "/", len(keys), flush=True)
        q = lambda a: dict(p50=float(np.median(a)), p99=float(np.quantile(a, 0.99)), max=float(a.max()))  # noqa: E731
        dev = np.concatenate(dev_a) if dev_a else None
        devf = np.concatenate(dev_f)
        conv = {k: float(np.mean([abs(c[k][0] - c[k][1]) <= 0.05 * c[k][1] + 1e-12 for c in conv_b])) for k in conv_b[0]}
        val = dict(dev_dempster_vs_exact=q(dev) if dev is not None else None, dev_fix_dempster_vs_exact=q(devf),
                   convergence_share_within_5pct=conv, n_checked_cells=len(conv_b),
                   nb_max=max(f[k]["nb_max"] for f in frames for k in f), n_capped=sum(f[k]["n_capped"] for f in frames for k in f))
        path.write_text(json.dumps({"validation": val, "cells": cells}))
        print(stem, "validation", json.dumps(val)[:400], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
