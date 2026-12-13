"""Post hoc, descriptive (v8 of the paper; no new model, data or hypothesis): reruns every direction x seed of run.py
with the recorded seeds into results_rows/, checks that every clean- and fault-row RMSE reproduces results/, and saves
the per-row source outputs, MoNIG output and gate mask, so that the concentration of MoNIG's fault-row error can be
described. python rows_all.py   then   python rows_summary.py"""
import json
from pathlib import Path

import numpy as np

import run as R

HERE = Path(__file__).parent
OUT = HERE / "results_rows"
OUT.mkdir(exist_ok=True)
cap = {}
_fuse, _nanmedian = R.monig_fuse, np.nanmedian


def spy_fuse(G, V, A, B):
    M = _fuse(G, V, A, B)
    cap.update(G=G.copy(), V=V.copy(), A=A.copy(), B=B.copy(), M={k: v.copy() for k, v in M.items()})
    return M


def spy_nanmedian(x, *a, **k):
    if isinstance(x, np.ndarray) and x.ndim == 2 and "keep" not in cap:
        cap["keep"] = np.isfinite(x)
    return _nanmedian(x, *a, **k)


R.monig_fuse = spy_fuse
D = R.load()
for d in ("D1", "D2"):
    for s in (0, 1, 2):
        if (OUT / f"{d}_seed{s}_rows.npz").exists():
            continue
        cap.clear()
        R.OUT = OUT / "tmp"
        R.OUT.mkdir(exist_ok=True)
        np.nanmedian = spy_nanmedian
        res = R.run(d, s, D)
        np.nanmedian = _nanmedian
        ref = json.loads((HERE / f"results/{d}_seed{s}.json").read_text())
        diff = max(abs(res["rmse"][m][g] - ref["rmse"][m][g]) for m in ref["rmse"] for g in ("fault", "clean"))
        te = 1 if d == "D2" else 2
        common = None
        for u in R.UNITS:
            x = D[u]
            ok = (x["phase"] == te) & np.isfinite(x["X"]).all(1) & ~x["warm"]
            common = set(x["t"][ok]) if common is None else common & set(x["t"][ok])
        tt = np.array(sorted(common))
        F = np.column_stack([D[u]["fault"][np.searchsorted(D[u]["t"], tt)] for u in R.UNITS])
        Y = D[R.UNITS[0]]["y"][np.searchsorted(D[R.UNITS[0]]["t"], tt)].astype(float)
        np.savez_compressed(OUT / f"{d}_seed{s}_rows.npz", t=tt, y=Y, F=F, G=cap["G"], V=cap["V"], A=cap["A"],
                            B=cap["B"], keep=cap["keep"], monig_loc=cap["M"]["loc"], monig_ale=cap["M"]["ale"],
                            monig_epi=cap["M"]["epi"], reproduction_diff=diff)
        print(d, s, "reproduction diff", diff, flush=True)
