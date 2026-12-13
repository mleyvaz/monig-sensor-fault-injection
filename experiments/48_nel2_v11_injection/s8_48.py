"""Exp. 48, SensEURCity Zagreb NO2: known-fault injection on 16 fresh clean windows per direction (not overlapping the
exp. 47 windows), saved exp. 47 models, seeds 0-2; secondary learned fusions on seed 0.
python s8_48.py D1|D2 [seeds]  ->  results/s8_<D>.json"""
import json
import sys
import time

import numpy as np
import torch

from common48 import E46, E47, MAJOR, OUT, SINGLE, Recorder, agree_scale, choose_windows, core_rules, inject, summ

torch.set_num_threads(2)
sys.path.insert(0, str(E47))
import inject as I47  # noqa: E402  (exp. 47: data, models, learned-fusion rules)

R42, UNITS, K = I47.R42, I47.UNITS, I47.K
L, W, FMAJ = 120, 16, 8
SECONDARY = ("MoNIG_full", "RBA_clean", "RBA_all", "RBA_trainrows")


def load_der(direction, seed):
    S = torch.load(E47 / f"results/models/s8_{direction}_seed{seed}.pt", weights_only=False)
    der = []
    for st in S["der"]:
        m = R42.r16.DER(5)
        m.load_state_dict(st)
        m.eval()
        der.append(m)
    return S, der


def main(direction, seeds):
    D = R42.load()
    r0 = np.load(E46 / f"results/rows/s8_{direction}_seed0.npz", allow_pickle=True)
    tt, F = r0["t"], r0["F"]
    old, _ = I47.windows(tt, F, direction)  # the 8 exp. 47 windows, excluded
    clean = F.sum(1) == 0
    cs = np.r_[0, np.cumsum(~clean)]
    ok = (cs[L:] - cs[:-L]) == 0
    big = np.r_[0, np.cumsum(np.diff(tt) > 2)]
    ok &= (big[L - 1:] - big[:len(tt) - L + 1]) == 0
    seed_w = 4800 if direction == "D1" else 4900
    wins, n_el = choose_windows(ok, L, W, np.random.default_rng(seed_w), exclude=old)
    print(direction, "eligible", n_el, "windows", len(wins), flush=True)
    rng = np.random.default_rng(seed_w + 1)
    sign = rng.choice([-1.0, 1.0], size=(len(wins), K))
    spk = rng.random((len(wins), K, L)) < 0.05
    rng2 = np.random.default_rng(seed_w + 2)
    maj = [np.sort(rng2.choice(K, FMAJ, replace=False)) for _ in wins]
    out_mask = np.ones(len(tt), bool)
    for s0 in wins:
        out_mask[s0:s0 + L] = False
    idx = {u: np.searchsorted(D[u]["t"], tt) for u in UNITS}
    rec, sec = Recorder(), Recorder()
    info = {"direction": direction, "eligible_starts": int(n_el), "windows": wins, "exp47_windows": old,
            "majority": [m.tolist() for m in maj], "runs": []}
    for seed in seeds:
        path = OUT / f"s8_{direction}_seed{seed}.json"  # one file per seed (resumable)
        if path.exists():
            continue
        rec, sec = Recorder(), Recorder()
        info["runs"] = []
        t0 = time.time()
        rows = np.load(E46 / f"results/rows/s8_{direction}_seed{seed}.npz", allow_pickle=True)
        y = rows["y"]
        S, der = load_der(direction, seed)
        full = seed == 0 and S.get("monig_full") is not None
        if full:
            _, _, mf, rba, moe = I47.load_models(direction, seed)
        scale = agree_scale(rows["G"], out_mask)
        run = f"{direction}_s{seed}"
        worst = 0.0
        for w, s0 in enumerate(wins):
            sl = slice(s0, s0 + L)
            yy = y[sl]
            raw = [D[u]["X"][idx[u][sl]] for u in UNITS]
            Zs = [(raw[k] - S["stats"][k][0]) / S["stats"][k][1] for k in range(K)]
            P = [I47.der1(der[k], Zs[k]) for k in range(K)]
            G0 = np.column_stack([p[0] for p in P]) * S["ysd"] + S["ymu"]
            V0, A0 = np.column_stack([p[1] for p in P]), np.column_stack([p[2] for p in P])
            B0 = np.column_stack([p[3] for p in P]) * S["ysd"] ** 2
            worst = max(worst, float(np.max(np.abs(G0 - rows["G"][sl]))))
            OOD0 = np.column_stack([np.abs(Z).max(1) for Z in Zs])
            p0, _, _ = core_rules(G0, V0, A0, B0, OOD0, S["thr"], S["hw"], scale)
            rec.add_base(run, f"{direction}_w{w}", p0, yy)
            if full:
                q0, _ = I47.rules(G0, V0, A0, B0, OOD0, Zs, S, mf, rba, moe)
                sec.add_base(run, f"{direction}_w{w}", {k: q0[k] for k in SECONDARY + ("MoNIG", "median", "gate_median") if k in q0}, yy)

            def fused(units, typ, m):
                G, V, A, B, O = G0.copy(), V0.copy(), A0.copy(), B0.copy(), OOD0.copy()
                Z2 = list(Zs)
                sg = sign[w, units[0]]
                for k in units:
                    x = inject(raw[k], typ, m, float(S["stats"][k][1][0]), sign[w, k] if len(units) == 1 else sg, spk[w, k])
                    Zk = (x - S["stats"][k][0]) / S["stats"][k][1]
                    g, v, a, b = I47.der1(der[k], Zk)
                    G[:, k], V[:, k], A[:, k], B[:, k] = g * S["ysd"] + S["ymu"], v, a, b * S["ysd"] ** 2
                    O[:, k] = np.abs(Zk).max(1)
                    Z2[k] = Zk
                p, keep, nbad = core_rules(G, V, A, B, O, S["thr"], S["hw"], scale)
                lognu = np.log(V[:, units]) - np.log(V0[:, units])
                rec.add(run, f"{direction}_w{w}", typ, m, units, p, yy, lognu, ~keep[:, units], nbad)
                if full:
                    q, _ = I47.rules(G, V, A, B, O, Z2, S, mf, rba, moe)
                    sec.add(run, f"{direction}_w{w}", typ, m, units, {k: q[k] for k in SECONDARY + ("MoNIG", "median", "gate_median") if k in q},
                            yy, lognu, ~keep[:, units], 0)

            for k in range(K):
                for typ, m in SINGLE:
                    fused([k], typ, m)
            for typ, m in MAJOR:
                fused(list(maj[w]), typ, m)
            print(run, f"window {w + 1}/{len(wins)}", f"{time.time() - t0:.0f}s", flush=True)
        info["runs"].append(dict(run=run, reproduction_maxabs=worst))
        assert worst < 1e-6, worst
        path.write_text(json.dumps({"info": info, "base": rec.base, "cells": rec.cells,
                                    "secondary": {"base": sec.base, "cells": sec.cells}}))


if __name__ == "__main__":
    main(sys.argv[1], [int(s) for s in sys.argv[2:]] or [0, 1, 2])
