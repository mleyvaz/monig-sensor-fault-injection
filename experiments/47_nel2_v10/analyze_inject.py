"""Exp. 47, Task 2 analysis (definitions in README.md). Reads results/inject/cells_*.npz, writes results/inject.json.
Intervals: percentile 95%, 2,000 bootstrap draws over windows (a window brings the cells of all units and seeds)."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAIRS = [("gate_median", "MoNIG"), ("gate_median", "median"), ("median", "MoNIG"), ("gate_median", "MoNIG_full"),
         ("gate_median", "RBA_clean"), ("gate_median", "RBA_all"), ("gate_median", "brooks_iyengar"), ("RBA_all", "MoNIG"),
         ("gate_median", "RBA_trainrows"), ("RBA_trainrows", "MoNIG")]
NB = 2000


def main():
    files = sorted(HERE.glob("results/inject/cells_*.npz"))
    cells = []
    for p in files:
        d = np.load(p, allow_pickle=True)
        direction, seed = p.stem.split("_")[1], int(p.stem.split("seed")[1])
        names = [str(n) for n in d["names"]]
        cells.append(dict(direction=direction, seed=seed, names=names, err=d["err"], base=d["base"], type=d["type"],
                          m=d["m"], win=d["win"], unit=d["unit"], lognu=d["lognu"], gate=d["gate_inj"]))
    names = cells[0]["names"]
    ri = {n: i for i, n in enumerate(names)}
    combos = sorted({(str(t), int(m)) for c in cells for t, m in zip(c["type"], c["m"])})
    clusters = sorted({(c["direction"], int(w)) for c in cells for w in c["win"]})
    cid = {c: i for i, c in enumerate(clusters)}
    nC, nR = len(clusters), len(names)
    L = cells[0]["err"].shape[2]
    thirds = {"all": slice(0, L), "last_third": slice(2 * L // 3, L), "first_third": slice(0, L // 3)}
    out = {"n_runs": len(cells), "runs": [f"{c['direction']}_seed{c['seed']}" for c in cells], "n_windows": nC,
           "rules": names, "combos": {}}
    rng = np.random.default_rng(47700)
    draws_idx = [rng.integers(0, nC, nC) for _ in range(NB)]
    store = {}
    for typ, m in combos:
        R = {}
        for part, sl in thirds.items():
            SS, N, SSb = np.zeros((nC, nR)), np.zeros(nC), np.zeros((nC, nR))
            allerr = []
            for c in cells:
                sel = (c["type"] == typ) & (c["m"] == m)
                e = c["err"][sel][:, :, sl].astype(float)
                b = c["base"][c["win"][sel]][:, :, sl].astype(float)
                for j, w in enumerate(c["win"][sel]):
                    i = cid[(c["direction"], int(w))]
                    SS[i] += (e[j] ** 2).sum(1)
                    SSb[i] += (b[j] ** 2).sum(1)
                    N[i] += e.shape[2]
                allerr.append(e.transpose(1, 0, 2).reshape(nR, -1))
            allerr = np.concatenate(allerr, 1)
            rm = np.sqrt(SS.sum(0) / N.sum())
            rb = np.sqrt(SSb.sum(0) / N.sum())
            P = {"rmse": dict(zip(names, rm.tolist())), "rmse_uninjected": dict(zip(names, rb.tolist())),
                 "excess_rmse": dict(zip(names, (rm - rb).tolist())),
                 "medae": dict(zip(names, np.median(allerr, 1).tolist())), "pairs": {}}
            D = np.array([np.sqrt(SS[ix].sum(0) / N[ix].sum()) for ix in draws_idx])  # (NB, nR)
            for a, b in [p for p in PAIRS if p[0] in ri and p[1] in ri]:
                dd = D[:, ri[a]] - D[:, ri[b]]
                P["pairs"][f"{a}-{b}"] = {"diff": float(rm[ri[a]] - rm[ri[b]]), "lo": float(np.percentile(dd, 2.5)),
                                          "hi": float(np.percentile(dd, 97.5))}
            for dr in ("D1", "D2"):
                ix = [cid[c] for c in clusters if c[0] == dr]
                if ix:
                    r2 = np.sqrt(SS[ix].sum(0) / N[ix].sum())
                    P[f"rmse_{dr}"] = dict(zip(names, r2.tolist()))
            store[(typ, m, part)] = D
            R[part] = P
        # injected unit: evidence ratio and gate
        lg = np.concatenate([c["lognu"][(c["type"] == typ) & (c["m"] == m)] for c in cells])
        gt = np.concatenate([c["gate"][(c["type"] == typ) & (c["m"] == m)] for c in cells])
        cm = np.median(lg, 1)
        R["evidence"] = {"n_cells": int(len(lg)), "median_cell_ratio": float(np.exp(np.median(cm))),
                         "share_cells_ratio_above_1": float(np.mean(cm > 0)), "share_cells_ratio_above_2": float(np.mean(cm > np.log(2))),
                         "share_cells_ratio_below_half": float(np.mean(cm < -np.log(2))),
                         "share_minutes_ratio_above_1": float(np.mean(lg > 0)),
                         "last_third_median_cell_ratio": float(np.exp(np.median(np.median(lg[:, 2 * L // 3:], 1)))),
                         "first_third_median_cell_ratio": float(np.exp(np.median(np.median(lg[:, :L // 3], 1)))),
                         "gate_fired_share_minutes": float(gt.mean()),
                         "gate_fired_last_third": float(gt[:, 2 * L // 3:].mean())}
        out["combos"][f"{typ}_m{m}"] = R
    # abrupt vs gradual: difference-in-differences at the same magnitude (same bootstrap draws)
    did = {}
    for m in sorted({m for t, m in combos if t == "drift"}):
        for part in ("all", "last_third"):
            for a, b in (("gate_median", "MoNIG"), ("median", "MoNIG"), ("gate_median", "RBA_all")):
                for abrupt in ("step", "spikes"):
                    if (abrupt, m, part) not in store:
                        continue
                    Ds, Dd = store[(abrupt, m, part)], store[("drift", m, part)]
                    v = (Ds[:, ri[a]] - Ds[:, ri[b]]) - (Dd[:, ri[a]] - Dd[:, ri[b]])
                    ps, pd_ = out["combos"][f"{abrupt}_m{m}"][part]["rmse"], out["combos"][f"drift_m{m}"][part]["rmse"]
                    did[f"{abrupt}-drift_m{m}_{part}_{a}-{b}"] = {
                        "diff": (ps[a] - ps[b]) - (pd_[a] - pd_[b]), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}
    out["did"] = did
    (HERE / "results/inject.json").write_text(json.dumps(out, indent=1))
    print("written results/inject.json")


if __name__ == "__main__":
    main()
