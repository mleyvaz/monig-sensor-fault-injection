"""Exp. 47, Task 2: controlled fault injection (step, stuck, spikes, linear drift) into one SensEURCity unit at a time, on
clean test windows, with the retrained models of s8_train.py. Definitions in README.md (committed before this script).
python inject.py   ->  results/inject/cells_<dir>_seed<s>.npz"""
import sys
import types
from pathlib import Path

import numpy as np
import torch

from common47 import E46, ROOT, _rba_modules, claude_progress, rba_aggregate

sys.path.insert(0, str(ROOT / "experiments/42_nel2_senseurcity"))
import run as R42  # noqa: E402
from common import MoNIGFull, brooks_iyengar, predict_monig_full  # noqa: E402

HERE = Path(__file__).resolve().parent
r16, UNITS, K = R42.r16, R42.UNITS, R42.K
OUT = HERE / "results/inject"
OUT.mkdir(parents=True, exist_ok=True)
W, L, MS, SPIKE = 8, 120, (2, 5, 10), 0.05  # L: amendment 5
TYPES = [("step", m) for m in MS] + [("spikes", m) for m in MS] + [("drift", m) for m in MS] + [("stuck", 0)]


def windows(t, F, direction):
    clean = F.sum(1) == 0
    ok = np.ones(len(t) - L + 1, bool)
    cs = np.r_[0, np.cumsum(~clean)]
    ok &= (cs[L:] - cs[:-L]) == 0
    big = np.r_[0, np.cumsum(np.diff(t) > 2)]
    ok &= (big[L - 1:] - big[:len(t) - L + 1]) == 0
    starts = np.where(ok)[0]
    rng = np.random.default_rng(4700 + (0 if direction == "D1" else 100))
    chosen = []
    for s in rng.permutation(starts):
        if all(abs(s - c) >= L for c in chosen):
            chosen.append(int(s))
        if len(chosen) == W:
            break
    return sorted(chosen), len(starts)


def load_models(direction, seed):
    S = torch.load(HERE / f"results/models/s8_{direction}_seed{seed}.pt", weights_only=False)
    der = []
    for st in S["der"]:
        m = r16.DER(5)
        m.load_state_dict(st)
        m.eval()
        der.append(m)
    mf = MoNIGFull([5] * K)
    mf.load_state_dict(S["monig_full"])
    mf.eval()
    Model, _, moe = _rba_modules()
    rba = {}
    for v in ("clean", "all"):
        m = Model(types.SimpleNamespace(num_experts=K, embedding_dim=5 * K, hidden_dim=256, dropout=0.2))
        m.load_state_dict(S[f"rba_{v}"]["state"])
        m.eval()
        rba[v] = (m, S[f"rba_{v}"]["cm"], S[f"rba_{v}"]["cs"])
    tr = HERE / f"results/models/rbatr_s8_{direction}_seed{seed}.pt"
    if tr.exists():
        T = torch.load(tr, weights_only=False)
        m = Model(types.SimpleNamespace(num_experts=K, embedding_dim=5 * K, hidden_dim=256, dropout=0.2))
        m.load_state_dict(T["state"])
        m.eval()
        rba["trainrows"] = (m, T["cm"], T["cs"])
    return S, der, mf, rba, moe


def der1(m, Z):
    with torch.no_grad():
        return [o.numpy().astype(float) for o in m(torch.tensor(Z, dtype=torch.float32))]


def rules(G, V, A, B, OOD, Zs, S, mf, rba, moe):
    keep = OOD <= S["thr"][None, :]
    keep[~keep.any(1)] = True
    M = R42.monig_fuse(G, V, A, B)
    Vg, Gg = np.where(keep, V, 0.0), np.where(keep, G, 0.0)
    Gs = np.sort(G, 1)
    out = {"MoNIG": M["loc"], "mean": G.mean(1), "median": np.median(G, 1), "gate_MoNIG": (Vg * Gg).sum(1) / Vg.sum(1),
           "gate_median": np.nanmedian(np.where(keep, G, np.nan), 1), "trimmed_mean": Gs[:, 2:-2].mean(1),
           "huber": R42.huber(G), "brooks_iyengar": brooks_iyengar(G, S["hw"])}
    out["MoNIG_full"] = predict_monig_full(mf, Zs)[0] * S["ysd"] + S["ymu"]
    C = np.concatenate(Zs, 1)
    Sc = (G - S["ymu"]) / S["ysd"]
    for v, (m, cm, cs) in rba.items():
        with torch.no_grad():
            mu = rba_aggregate(moe, m(torch.tensor(Sc, dtype=torch.float32), torch.tensor((C - cm) / cs, dtype=torch.float32)))[0][:, 0]
        out[f"RBA_{v}"] = mu.numpy().astype(float) * S["ysd"] + S["ymu"]
    return out, keep


def run(direction, seed, D, wins):
    path = OUT / f"cells_{direction}_seed{seed}.npz"
    if path.exists():
        return
    rows = np.load(E46 / f"results/rows/s8_{direction}_seed{seed}.npz", allow_pickle=True)
    tt, y = rows["t"], rows["y"]
    S, der, mf, rba, moe = load_models(direction, seed)
    idx = {u: np.searchsorted(D[u]["t"], tt) for u in UNITS}
    rng = np.random.default_rng(4700 + (0 if direction == "D1" else 100) + 1)  # signs and spike positions: same for all seeds
    sign = rng.choice([-1.0, 1.0], size=(W, K))
    spk = rng.random((W, K, L)) < SPIKE
    rec = {"err": [], "base_err": [], "type": [], "m": [], "win": [], "unit": [], "lognu": [], "gate_inj": [], "ood_inj": []}
    names = None
    for w, s0 in enumerate(wins):
        claude_progress("-n", f"exp47-inject-{direction}", f"seed {seed} window {w + 1}/{W}")
        sl = slice(s0, s0 + L)
        raw = [D[u]["X"][idx[u][sl]] for u in UNITS]  # float32, as in exp. 42
        Zs = [(raw[k] - S["stats"][k][0]) / S["stats"][k][1] for k in range(K)]
        P = [der1(der[k], Zs[k]) for k in range(K)]
        G0 = np.column_stack([p[0] for p in P]) * S["ysd"] + S["ymu"]
        V0, A0 = np.column_stack([p[1] for p in P]), np.column_stack([p[2] for p in P])
        B0 = np.column_stack([p[3] for p in P]) * S["ysd"] ** 2
        rep = float(np.max(np.abs(G0 - rows["G"][sl])))
        assert rep < 1e-6, rep
        OOD0 = np.column_stack([np.abs(Z).max(1) for Z in Zs])
        base, _ = rules(G0, V0, A0, B0, OOD0, Zs, S, mf, rba, moe)
        names = sorted(base)
        be = np.stack([np.abs(base[n] - y[sl]) for n in names]).astype(np.float32)
        for k, u in enumerate(UNITS):
            sd0 = float(S["stats"][k][1][0])
            for typ, m in TYPES:
                x = raw[k].copy()
                d = sign[w, k] * m * sd0
                if typ == "step":
                    x[:, 0] += d
                elif typ == "spikes":
                    x[spk[w, k], 0] += d
                elif typ == "drift":
                    x[:, 0] += d * np.arange(1, L + 1) / L
                else:
                    x[:, 0] = x[0, 0]
                Zk = (x - S["stats"][k][0]) / S["stats"][k][1]
                g, v, a, b = der1(der[k], Zk)
                G, V, A, B, OOD = G0.copy(), V0.copy(), A0.copy(), B0.copy(), OOD0.copy()
                G[:, k], V[:, k], A[:, k], B[:, k] = g * S["ysd"] + S["ymu"], v, a, b * S["ysd"] ** 2
                OOD[:, k] = np.abs(Zk).max(1)
                Z2 = list(Zs)
                Z2[k] = Zk
                pr, keep = rules(G, V, A, B, OOD, Z2, S, mf, rba, moe)
                rec["err"].append(np.stack([np.abs(pr[n] - y[sl]) for n in names]).astype(np.float32))
                rec["base_err"].append(w)
                rec["type"].append(typ)
                rec["m"].append(m)
                rec["win"].append(w)
                rec["unit"].append(k)
                rec["lognu"].append((np.log(v) - np.log(V0[:, k])).astype(np.float32))
                rec["gate_inj"].append(~keep[:, k])
                rec["ood_inj"].append(OOD[:, k].astype(np.float32))
        rec.setdefault("base", []).append(be)
    np.savez_compressed(path, names=np.array(names), err=np.stack(rec["err"]), base=np.stack(rec["base"]),
                        type=np.array(rec["type"]), m=np.array(rec["m"]), win=np.array(rec["win"]), unit=np.array(rec["unit"]),
                        lognu=np.stack(rec["lognu"]), gate_inj=np.stack(rec["gate_inj"]), ood_inj=np.stack(rec["ood_inj"]),
                        starts=np.array(wins), t_start=tt[np.array(wins)])
    print(direction, seed, "cells", len(rec["type"]), flush=True)


if __name__ == "__main__":
    D = R42.load()
    for direction in sys.argv[1:2] or ["D1", "D2"]:
        r0 = np.load(E46 / f"results/rows/s8_{direction}_seed0.npz", allow_pickle=True)
        wins, n_el = windows(r0["t"], r0["F"], direction)
        print(direction, "eligible window starts", n_el, "chosen", wins, flush=True)
        seeds = [int(s) for s in sys.argv[2:]] or [0, 1, 2]
        for s in seeds:
            pt = HERE / f"results/models/s8_{direction}_seed{s}.pt"
            if pt.exists() and torch.load(pt, weights_only=False)["monig_full"] is not None:
                run(direction, s, D, wins)
    print("done", flush=True)
