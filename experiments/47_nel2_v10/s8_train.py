"""Exp. 47: retrain the six SensEURCity runs of exp. 42/46 (same code path and seeds; must reproduce exp. 46's per-source
outputs), keep the model states and the clean validation residuals (Task 1: q99), retrain MoNIG with the published
objective (must reproduce exp. 46), and train RELIABLE-BA (official code; Task 3) in two variants.
python s8_train.py D1|D2   ->  results/models/s8_<dir>_seed<s>.pt, results/s8extra/s8_<dir>_seed<s>.npz"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from common47 import E46, ROOT, claude_progress, predict_rba, train_rba

sys.path.insert(0, str(ROOT / "experiments/42_nel2_senseurcity"))
import run as R42  # noqa: E402
from common import predict_monig_full, train_monig_full  # noqa: E402  (exp. 46)

HERE = Path(__file__).resolve().parent
r16, UNITS, K = R42.r16, R42.UNITS, R42.K
MOD, EXTRA = HERE / "results/models", HERE / "results/s8extra"
MOD.mkdir(parents=True, exist_ok=True)
EXTRA.mkdir(parents=True, exist_ok=True)
NOFULL = bool(int(__import__("os").environ.get("NOFULL", "0")))


def run(direction, seed, D):
    path = EXTRA / f"s8_{direction}_seed{seed}.npz"
    if path.exists():
        return
    t0 = time.time()
    bar = (f"exp47-s8-{direction}", f"seed {seed}")
    rows = np.load(E46 / f"results/rows/s8_{direction}_seed{seed}.npz", allow_pickle=True)
    tr_ph, te_ph = (1, 2) if direction == "D1" else (2, 1)
    # ---- exactly the per-source loop of exp. 42/46 (same rng draws, same order)
    rng = np.random.default_rng(4200 + seed + (0 if direction == "D1" else 100))
    ys = np.concatenate([D[u]["y"][(D[u]["phase"] == tr_ph)] for u in UNITS])
    ymu, ysd = float(ys.mean()), float(ys.std())
    models, stats, thr, hw, vres, vstart = [], [], [], [], {}, []
    for k, u in enumerate(UNITS):
        claude_progress("-n", bar[0], bar[1] + f" source {k + 1}/{K}")
        d = D[u]
        ok = (d["phase"] == tr_ph) & ~d["anyflag"] & np.isfinite(d["X"]).all(1)
        idx = np.where(ok)[0]
        idx = idx[np.argsort(d["t"][idx])]
        n_va = int(0.2 * len(idx))
        va, tr = idx[-n_va:], idx[:-n_va]
        if len(tr) > 20000:
            tr = np.sort(rng.choice(tr, 20000, replace=False))
        mu, sd = d["X"][tr].mean(0), d["X"][tr].std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        stats.append((mu, sd))
        m = r16.train((d["X"][tr] - mu) / sd, (d["y"][tr] - ymu) / ysd, 1000 * seed + k + (0 if direction == "D1" else 500), 100, 256)
        models.append(m)
        thr.append(float(np.quantile(np.abs((d["X"][va] - mu) / sd).max(1), 0.999)))
        r16.K = 1
        gv = r16.predict([m], [(d["X"][va] - mu) / sd])[0][:, 0] * ysd + ymu
        r16.K = K
        res = np.abs(gv - d["y"][va])
        hw.append(float(np.quantile(res, 0.95)))
        vres[u] = res.astype(np.float32)
        vstart.append(int(d["t"][va].min()))
        gc.collect()
    hw = np.array(hw)
    # ---- test rows, as exp. 42/46; reproduction check against the saved rows
    tt = rows["t"]
    Xs = []
    for k, u in enumerate(UNITS):
        d = D[u]
        ii = np.searchsorted(d["t"], tt)
        assert np.array_equal(d["t"][ii], tt)
        mu, sd = stats[k]
        Xs.append((d["X"][ii] - mu) / sd)
    G, V, A, B = r16.predict(models, Xs)
    G = G * ysd + ymu
    rep = {"G_maxabs": float(np.max(np.abs(G - rows["G"]))), "V_maxrel": float(np.max(np.abs(V / rows["V"] - 1))),
           "hw_maxabs": float(np.max(np.abs(hw - rows["hw"]))), "thr_maxabs": float(np.max(np.abs(np.array(thr) - rows["thr"])))}
    print(direction, seed, "DER reproduction", rep, f"{time.time() - t0:.0f}s", flush=True)
    # ---- MoNIG with the published objective, exactly as exp. 46
    joint = None
    for u in UNITS:
        d = D[u]
        ok = (d["phase"] == tr_ph) & ~d["anyflag"] & np.isfinite(d["X"]).all(1)
        joint = set(d["t"][ok]) if joint is None else joint & set(d["t"][ok])
    tj = np.array(sorted(joint))
    n_va = int(0.2 * len(tj))
    tva, ttr = tj[-n_va:], tj[:-n_va]
    rng2 = np.random.default_rng(46000 + seed + (0 if direction == "D1" else 100))
    if len(ttr) > 20000:
        ttr = np.sort(rng2.choice(ttr, 20000, replace=False))
    Xtr, Xva, ytr, yva = [], [], None, None
    for k, u in enumerate(UNITS):
        d = D[u]
        mu, sd = stats[k]
        itr, iva = np.searchsorted(d["t"], ttr), np.searchsorted(d["t"], tva)
        Xtr.append((d["X"][itr] - mu) / sd)
        Xva.append((d["X"][iva] - mu) / sd)
        if ytr is None:
            ytr, yva = (d["y"][itr] - ymu) / ysd, (d["y"][iva] - ymu) / ysd
    if NOFULL:  # amendment 3: MoNIG full is not retrained for seeds 1 and 2 (its exp. 46 predictions are kept)
        mf = None
        rep["MoNIG_full_maxabs"] = None
    else:
        mf, _ = train_monig_full(Xtr, ytr, Xva, yva, 46000 + 1000 * seed + (0 if direction == "D1" else 500),
                                 tag=(bar[0], f"seed {seed} MoNIG full"))
        loc, _ = predict_monig_full(mf, Xs)
        rep["MoNIG_full_maxabs"] = float(np.max(np.abs(loc * ysd + ymu - rows["pred_MoNIG_full"])))
    print(direction, seed, "MoNIG full reproduction", rep["MoNIG_full_maxabs"], f"{time.time() - t0:.0f}s", flush=True)
    # ---- RELIABLE-BA: rows of the training phase after every unit's DER validation block began (held out from all DERs)
    tstart = max(vstart)
    sets = {}
    for variant in ("clean", "all"):
        common = None
        for u in UNITS:
            d = D[u]
            ok = (d["phase"] == tr_ph) & (d["t"] >= tstart) & np.isfinite(d["X"]).all(1) & ~d["warm"]
            if variant == "clean":
                ok &= ~d["anyflag"]
            common = set(d["t"][ok]) if common is None else common & set(d["t"][ok])
        sets[variant] = np.array(sorted(common))
    rba_out = {}
    states = {"der": [m.state_dict() for m in models], "monig_full": None if mf is None else mf.state_dict()}
    S_te = (G - ymu) / ysd
    C_te = np.concatenate(Xs, 1)
    for variant, tv in sets.items():
        Xr = []
        y = None
        n_flag = 0
        for k, u in enumerate(UNITS):
            d = D[u]
            ii = np.searchsorted(d["t"], tv)
            mu, sd = stats[k]
            Xr.append((d["X"][ii] - mu) / sd)
            n_flag += int(d["fault"][ii].sum())
            if y is None:
                y = (d["y"][ii] - ymu) / ysd
        Gr = r16.predict(models, Xr)[0]
        Cr = np.concatenate(Xr, 1)
        ntr = int(0.7 * len(tv))
        rs = np.random.default_rng(47100 + seed + (0 if direction == "D1" else 100))
        itr = np.sort(rs.choice(ntr, min(ntr, 3500), replace=False))
        iva = ntr + np.sort(rs.choice(len(tv) - ntr, min(len(tv) - ntr, 1500), replace=False))
        R = train_rba(Gr[itr], Cr[itr], y[itr], Gr[iva], Cr[iva], y[iva], 47000 + 1000 * seed + (0 if direction == "D1" else 500),
                      tag=(bar[0], f"seed {seed} RBA-{variant}"))
        mu_te, r_te, nu_te = predict_rba(R, S_te, C_te)
        rba_out[variant] = dict(pred=mu_te * ysd + ymu, r=r_te.astype(np.float32), nu=nu_te.astype(np.float32),
                                n_rows=len(tv), n_flag_pairs=n_flag, val_mae=R["val_mae"] * ysd, best_epoch=R["best_epoch"],
                                epochs_run=R["epochs_run"])
        states[f"rba_{variant}"] = {"state": R["model"].state_dict(), "cm": R["cm"], "cs": R["cs"]}
        print(direction, seed, f"RBA-{variant}", {k: v for k, v in rba_out[variant].items() if np.isscalar(v)},
              f"{time.time() - t0:.0f}s", flush=True)
    states.update(stats=stats, thr=np.array(thr), hw=hw, ymu=ymu, ysd=ysd)
    torch.save(states, MOD / f"s8_{direction}_seed{seed}.pt")
    np.savez_compressed(path, units=np.array(UNITS), ymu=ymu, ysd=ysd, hw=hw, thr=np.array(thr),
                        q99=np.array([np.quantile(vres[u], 0.99) for u in UNITS]),
                        q999=np.array([np.quantile(vres[u], 0.999) for u in UNITS]),
                        n_val=np.array([len(vres[u]) for u in UNITS]), rep=json.dumps(rep), tstart=tstart,
                        **{f"vres_{u}": vres[u] for u in UNITS},
                        **{f"rba_{v}_{k}": np.asarray(x) for v, o in rba_out.items() for k, x in o.items()})
    print(direction, seed, "done", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    D = R42.load()
    direction = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2:]] or [0, 1, 2]
    for s in seeds:
        run(direction, s, D)
    claude_progress("-n", f"exp47-s8-{direction}", "done")
    print("all done", flush=True)
