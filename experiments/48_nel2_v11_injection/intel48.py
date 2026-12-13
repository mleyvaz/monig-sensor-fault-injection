"""Exp. 48, Intel Lab: retrain the five DER sources of each of the 27 runs (exp. 20/47 code and seeds; must reproduce
exp. 46 test outputs), then inject known faults into clean test windows and fuse with every rule.
python intel48.py <target> [...]  ->  results/intel_<target>.json"""
import importlib.util
import json
import sys
import time

import numpy as np
import torch

from common48 import E46, E47, MAIN, MAJOR, OUT, SINGLE, Recorder, agree_scale, choose_windows, core_rules, inject

torch.set_num_threads(2)
spec = importlib.util.spec_from_file_location("r20", MAIN / "experiments/20_nel2_revision2/run.py")
r20 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r20)
r16, r17, K = r20.r16, r20.r17, r20.K
sys.path.insert(0, str(E47))
from intel_train import load_df  # noqa: E402  (exp. 47 data build)

TARGETS = [31, 45, 47]
L, W, FMAJ, SPAN = 60, 8, 3, 1200


def main(t):
    path = OUT / f"intel_{t}.json"
    if path.exists():
        return
    ti = TARGETS.index(t)
    df, locs = load_df()
    tab, sources = r17.build(df, locs, int(t))
    Vd = tab[[f"valid{k}" for k in range(K)]].astype(bool).to_numpy()
    feat = lambda k: tab[[f"temperature{k}", f"humidity{k}", f"light{k}"]].to_numpy(float)  # noqa: E731
    raw = [feat(k) for k in range(K)]
    y = tab["y"].to_numpy(float)
    day = tab["day"].to_numpy()
    epoch = tab.index.to_numpy()
    rec, info = Recorder(), {"target": t, "sources": sources, "runs": []}
    for o, (dv, dt) in enumerate(r20.ORIGINS):
        tr = (day < dv) & Vd.all(1)
        te = np.where(day >= dt)[0]
        stats = [(raw[k][tr].mean(0), np.where(raw[k][tr].std(0) < 1e-6, 1.0, raw[k][tr].std(0))) for k in range(K)]
        Xs = [(raw[k] - stats[k][0]) / stats[k][1] for k in range(K)]
        # windows (amendment 2): L consecutive rows of the CLEAN test subsequence (all sources valid), spanning at most
        # SPAN epochs (about 10 h); the test set is reduced to that subsequence for windows and injection
        assert np.all(np.diff(epoch[te]) > 0), "test rows not in epoch order"
        te_all = te
        te = te[Vd[te].all(1)]
        ep = epoch[te]
        ok = (ep[L - 1:] - ep[:len(ep) - L + 1]) <= SPAN
        seed_w = 4810 + 100 * ti + 10 * o
        wins, n_el = choose_windows(ok, L, W, np.random.default_rng(seed_w))
        rng = np.random.default_rng(seed_w + 1)
        sign = rng.choice([-1.0, 1.0], size=(len(wins), K))
        spk = rng.random((len(wins), K, L)) < 0.05
        rng2 = np.random.default_rng(seed_w + 2)
        maj = [np.sort(rng2.choice(K, FMAJ, replace=False)) for _ in wins]
        out_mask = np.ones(len(te_all), bool)
        for s0 in wins:
            out_mask[np.isin(te_all, te[s0:s0 + L])] = False
        for seed in (0, 1, 2):
            t0 = time.time()
            rows = np.load(E46 / f"results/rows/intel_{t}_o{o}_seed{seed}.npz", allow_pickle=True)
            rs = np.random.default_rng(seed)
            idx = np.where(tr)[0]
            if len(idx) > 5000:
                idx = rs.choice(idx, 5000, replace=False)
            der = [r16.train(X[idx], y[idx], seed * 10 + k, 200, 512) for k, X in enumerate(Xs)]
            G, V, A, B = r16.predict(der, [X[te_all] for X in Xs])
            rep = float(np.max(np.abs(G - rows["G"])))
            run = f"{t}_o{o}_s{seed}"
            info["runs"].append(dict(run=run, reproduction_maxabs=rep, eligible_starts=int(n_el), windows=wins,
                                     majority=[m.tolist() for m in maj]))
            if rep >= 1e-6:
                print(run, "NOT REPRODUCED", rep, flush=True)
                continue
            thr, hw = rows["thr"], rows["hw"]
            scale = agree_scale(G, out_mask)
            for w, s0 in enumerate(wins):
                sl = te[s0:s0 + L]
                yy = y[sl]
                Rw = [raw[k][sl] for k in range(K)]
                Z0 = [(Rw[k] - stats[k][0]) / stats[k][1] for k in range(K)]
                G0, V0, A0, B0 = r16.predict(der, Z0)
                OOD0 = np.column_stack([np.abs(Z).max(1) for Z in Z0])
                p0, _, _ = core_rules(G0, V0, A0, B0, OOD0, thr, hw, scale)
                rec.add_base(run, f"{t}_o{o}_w{w}", p0, yy)

                def fused(units, typ, m):
                    G1, V1, A1, B1, O1 = G0.copy(), V0.copy(), A0.copy(), B0.copy(), OOD0.copy()
                    sg = sign[w, units[0]]
                    for k in units:
                        x = inject(Rw[k], typ, m, stats[k][1][0], sign[w, k] if len(units) == 1 else sg, spk[w, k])
                        Zk = (x - stats[k][0]) / stats[k][1]
                        g, v, a, b = r16.predict([der[k]] * K, [Zk] * K)
                        G1[:, k], V1[:, k], A1[:, k], B1[:, k] = g[:, 0], v[:, 0], a[:, 0], b[:, 0]
                        O1[:, k] = np.abs(Zk).max(1)
                    p, keep, nbad = core_rules(G1, V1, A1, B1, O1, thr, hw, scale)
                    lognu = np.log(V1[:, units]) - np.log(V0[:, units])
                    rec.add(run, f"{t}_o{o}_w{w}", typ, m, units, p, yy, lognu, ~keep[:, units], nbad)

                for k in range(K):
                    for typ, m in SINGLE:
                        fused([k], typ, m)
                for typ, m in MAJOR:
                    fused(list(maj[w]), typ, m)
            print(run, f"rep {rep:.1e}", f"windows {len(wins)} of {n_el} starts", f"{time.time() - t0:.0f}s", flush=True)
    path.write_text(json.dumps({"info": info, "base": rec.base, "cells": rec.cells}))


if __name__ == "__main__":
    for t in sys.argv[1:] or TARGETS:
        main(int(t))
