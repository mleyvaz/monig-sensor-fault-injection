"""Exp. 48b / 48c (amendment 4), SensEURCity. Same as s8_48.py (without the secondary learned fusions, which are not
re-run) plus validation-calibrated agreement scale, the amendment 4 rules and per-row dumps.
python s8_48b.py b|c D1|D2 [seeds]
  b: the exp. 48 windows (reproduction gate against results/s8_<D>_seed<s>.json)  ->  results/48b/s8_<D>_seed<s>
  c: new confirmation windows (rng 5800/5900, excluding exp. 47 and 48 windows)   ->  results/48c/s8_<D>_seed<s>"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):  # memory: one BLAS thread
    os.environ.setdefault(_v, "1")
import json
import sys
import time

import numpy as np
import torch

from common48 import E46, E47, MAJOR, OUT, SINGLE, agree_scale, choose_windows, inject
from common48b import OUTB, OUTC, Dumper, rules_b, val_scale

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


def main(mode, direction, seeds):
    D = R42.load()
    tr_ph = 1 if direction == "D1" else 2
    r0 = np.load(E46 / f"results/rows/s8_{direction}_seed0.npz", allow_pickle=True)
    tt, F = r0["t"], r0["F"]
    old, _ = I47.windows(tt, F, direction)  # the 8 exp. 47 windows, excluded
    clean = F.sum(1) == 0
    cs = np.r_[0, np.cumsum(~clean)]
    ok = (cs[L:] - cs[:-L]) == 0
    big = np.r_[0, np.cumsum(np.diff(tt) > 2)]
    ok &= (big[L - 1:] - big[:len(tt) - L + 1]) == 0
    seed_w = 4800 if direction == "D1" else 4900
    wins48, _ = choose_windows(ok, L, W, np.random.default_rng(seed_w), exclude=old)
    ref = json.loads((OUT / f"s8_{direction}_seed0.json").read_text())["info"]["windows"]
    assert wins48 == ref, (wins48, ref)
    if mode == "b":
        wins, n_el = choose_windows(ok, L, W, np.random.default_rng(seed_w), exclude=old)
    else:
        seed_w = 5800 if direction == "D1" else 5900
        wins, n_el = choose_windows(ok, L, W, np.random.default_rng(seed_w), exclude=list(old) + list(wins48))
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
    info = {"direction": direction, "mode": mode, "eligible_starts": int(n_el), "windows": wins, "exp47_windows": old,
            "majority": [m.tolist() for m in maj], "runs": []}
    for seed in seeds:
        stem = (OUTB if mode == "b" else OUTC) / f"s8_{direction}_seed{seed}"  # one file per seed (resumable)
        if (stem.parent / (stem.name + ".json")).exists():
            continue
        rec = Dumper()
        info["runs"] = []
        t0 = time.time()
        rows = np.load(E46 / f"results/rows/s8_{direction}_seed{seed}.npz", allow_pickle=True)
        y = rows["y"]
        S, der = load_der(direction, seed)
        scale = agree_scale(rows["G"], out_mask)
        # amendment 4.2: joint clean validation rows (exp. 47 RELIABLE-BA "clean" set: training phase, t >= tstart)
        tstart = int(np.load(E47 / f"results/s8extra/s8_{direction}_seed{seed}.npz")["tstart"])
        common = None
        for u in UNITS:
            d = D[u]
            okv = (d["phase"] == tr_ph) & (d["t"] >= tstart) & np.isfinite(d["X"]).all(1) & ~d["warm"] & ~d["anyflag"]
            common = set(d["t"][okv]) if common is None else common & set(d["t"][okv])
        tv = np.array(sorted(common))
        Gva = np.column_stack([I47.der1(der[k], (D[u]["X"][np.searchsorted(D[u]["t"], tv)] - S["stats"][k][0])
                                        / S["stats"][k][1])[0] for k, u in enumerate(UNITS)]) * S["ysd"] + S["ymu"]
        scale_val = val_scale(Gva)
        tau = float(np.median(S["hw"]))
        day = tt // 1440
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
            p0, keep0, _, inv0 = rules_b(G0, V0, A0, B0, OOD0, S["thr"], S["hw"], scale, scale_val)
            rec.add_base(run, f"{direction}_w{w}", p0, yy, G0, V0, A0, B0, keep0, inv0, tau, day[sl])
            w00 = V0 / V0.sum(1, keepdims=True)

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
                p, keep, nbad, inv = rules_b(G, V, A, B, O, S["thr"], S["hw"], scale, scale_val)
                mask = spk[w, units[0]] if (typ == "spikes" and spk[w, units[0]].any()) else np.ones(L, bool)
                rec.add(run, f"{direction}_w{w}", typ, m, units, sign[w, units[0]], p, yy, G, V, A, B, V0, keep, inv,
                        nbad, tau, mask, day[sl], w00)

            for k in range(K):
                for typ, m in SINGLE:
                    fused([k], typ, m)
            for typ, m in MAJOR:
                fused(list(maj[w]), typ, m)
            print(run, f"window {w + 1}/{len(wins)}", f"{time.time() - t0:.0f}s", flush=True)
        info["runs"].append(dict(run=run, reproduction_maxabs=worst, n_val_rows=int(len(tv)), tstart=tstart,
                                 scale_test=scale.tolist(), scale_val=scale_val.tolist(),
                                 thr=np.asarray(S["thr"]).tolist(), hw=np.asarray(S["hw"]).tolist()))
        assert worst < 1e-6, worst
        rec.save(stem, info)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3:]] or [0, 1, 2])
