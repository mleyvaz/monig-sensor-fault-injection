"""Post hoc, descriptive: concentration of MoNIG's fault-row error in Study 8, from results_rows/ (see rows_all.py)."""
import json
from pathlib import Path

import numpy as np

import run as R

HERE = Path(__file__).parent
out = {}
for p in sorted((HERE / "results_rows").glob("D*_rows.npz")):
    d = np.load(p)
    F, y, G, V, keep = d["F"], d["y"], d["G"], d["V"], d["keep"]
    nf = F.sum(1)
    fr = (nf >= 1) & (nf <= 6)
    gm = np.array([np.median(G[i, keep[i]]) for i in range(len(G))])
    em, eg = np.abs(d["monig_loc"] - y)[fr], np.abs(gm - y)[fr]
    o = np.sort(em ** 2)[::-1]
    ratios = []  # faulty nu over median healthy nu, per faulty (row, source)
    for i in np.where(fr)[0]:
        h = np.median(V[i, ~F[i]])
        ratios += list(V[i, F[i]] / h)
    ratios = np.array(ratios)
    k = p.stem.replace("_rows", "")
    out[k] = {"n_fault_rows": int(fr.sum()), "reproduction_diff": float(d["reproduction_diff"]),
              "monig_rmse": float(np.sqrt(np.mean(em ** 2))), "gate_median_rmse": float(np.sqrt(np.mean(eg ** 2))),
              "monig_median_abs": float(np.median(em)), "gate_median_median_abs": float(np.median(eg)),
              "monig_rows_over_100ppb": int((em > 100).sum()), "gate_median_rows_over_100ppb": int((eg > 100).sum()),
              "monig_sse_share_top10": float(o[:10].sum() / o.sum()),
              "monig_rmse_without_top10": float(np.sqrt(np.sort(em ** 2)[:-10].mean())),
              "share_faulty_nu_above_healthy": float((ratios > 1).mean()),
              "nu_ratio_q": [float(np.quantile(ratios, q)) for q in (0.05, 0.5, 0.95)],
              "nu_ratio_max": float(ratios.max())}
(HERE / "results_rows/summary_rows.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
