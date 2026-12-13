"""Exp. 46: rerun of the six runs of Study 8 (experiment 42) with per-row outputs and two added rules. The body of
`run` follows experiment 42's run.py line by line (same seeds, same order of random draws); every recorded RMSE must be
reproduced. Additions are made after the original computations, so they cannot change them.
python s8_run.py   ->  results/rows/s8_<direction>_seed<seed>.npz"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

from common import brooks_iyengar, claude_progress, predict_monig_full, train_monig_full

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E42 = ROOT / "experiments/42_nel2_senseurcity"
sys.path.insert(0, str(E42))
import run as R42  # noqa: E402

r16, UNITS, K = R42.r16, R42.UNITS, R42.K
OUT = HERE / "results/rows"
OUT.mkdir(parents=True, exist_ok=True)


def run(direction, seed, D, step):
    path = OUT / f"s8_{direction}_seed{seed}.npz"
    if path.exists():
        return
    tag = ("s8-rerun-" + "".join(sys.argv[1:] or ["D1", "D2"]), f"{direction} seed {seed}")
    tr_ph, te_ph = (1, 2) if direction == "D1" else (2, 1)
    rng = np.random.default_rng(4200 + seed + (0 if direction == "D1" else 100))
    ys = np.concatenate([D[u]["y"][(D[u]["phase"] == tr_ph)] for u in UNITS])
    ymu, ysd = float(ys.mean()), float(ys.std())
    models, stats, thr, hw = [], [], [], []
    for k, u in enumerate(UNITS):
        claude_progress("-n", tag[0], tag[1] + f" source {k + 1}/{K}")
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
        # addition: clean-validation residual half-width of this source (Brooks-Iyengar interval)
        r16.K = 1
        gv = r16.predict([m], [(d["X"][va] - mu) / sd])[0][:, 0] * ysd + ymu
        r16.K = K
        hw.append(float(np.quantile(np.abs(gv - d["y"][va]), 0.95)))
        gc.collect()
    common = None
    for u in UNITS:
        d = D[u]
        ok = (d["phase"] == te_ph) & np.isfinite(d["X"]).all(1) & ~d["warm"]
        common = set(d["t"][ok]) if common is None else common & set(d["t"][ok])
    tt = np.array(sorted(common))
    Xs, F, OOD, Y = [], [], [], None
    for k, u in enumerate(UNITS):
        d = D[u]
        pos = {t: i for i, t in enumerate(d["t"])}
        ii = np.array([pos[t] for t in tt])
        mu, sd = stats[k]
        Z = (d["X"][ii] - mu) / sd
        Xs.append(Z)
        OOD.append(np.abs(Z).max(1))
        F.append(d["fault"][ii])
        if Y is None:
            Y = d["y"][ii].astype(float)
    F, OOD = np.column_stack(F), np.column_stack(OOD)
    G, V, A, B = r16.predict(models, Xs)
    G = G * ysd + ymu
    B = B * ysd ** 2
    keep = OOD <= np.array(thr)[None, :]
    keep[~keep.any(1)] = True
    M = R42.monig_fuse(G, V, A, B)
    Vg, Gg = np.where(keep, V, 0.0), np.where(keep, G, 0.0)
    gate_monig = (Vg * Gg).sum(1) / Vg.sum(1)
    Gs = np.sort(G, 1)
    preds = {"MoNIG": M["loc"], "mean": G.mean(1), "median": np.median(G, 1), "gate_MoNIG": gate_monig,
             "gate_median": np.nanmedian(np.where(keep, G, np.nan), 1), "trimmed_mean": Gs[:, 2:-2].mean(1),
             "huber": R42.huber(G)}
    nf = F.sum(1)
    reg = {"clean": nf == 0, "fault": (nf >= 1) & (nf <= 6), "majority": nf >= 7}
    ref = json.loads((E42 / f"results/{direction}_seed{seed}.json").read_text())
    diff = max(abs(R42.rmse(preds[m][r] - Y[r]) - ref["rmse"][m][g]) for m in preds for g, r in reg.items() if g != "majority")
    assert diff < 1e-9, (direction, seed, diff)
    assert abs(float(np.median(V[reg["fault"]][F[reg["fault"]]]) / np.median(V[reg["fault"]][~F[reg["fault"]]])) - ref["nu_ratio"]) < 1e-9 * max(1, ref["nu_ratio"])

    # ---- additions (after every original computation) ----
    preds["brooks_iyengar"] = brooks_iyengar(G, np.array(hw))
    # MoNIG trained end-to-end with the published objective, on minutes with all units present and unflagged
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
        assert np.array_equal(d["t"][itr], ttr) and np.array_equal(d["t"][iva], tva)
        Xtr.append((d["X"][itr] - mu) / sd)
        Xva.append((d["X"][iva] - mu) / sd)
        if ytr is None:
            ytr, yva = (d["y"][itr] - ymu) / ysd, (d["y"][iva] - ymu) / ysd
    mf, best = train_monig_full(Xtr, ytr, Xva, yva, 46000 + 1000 * seed + (0 if direction == "D1" else 500),
                                tag=(tag[0], f"{direction} seed {seed} MoNIG full"))
    loc, P = predict_monig_full(mf, Xs)
    preds["MoNIG_full"] = loc * ysd + ymu
    np.savez_compressed(path, t=tt, y=Y, F=F, G=G, V=V, A=A, B=B, keep=keep, ood=OOD, thr=np.array(thr), hw=np.array(hw),
                        units=np.array(UNITS), reproduction_diff=diff, n_joint_train=len(ttr), n_joint_val=len(tva),
                        full_val_l1=best * ysd, full_G=P[0] * ysd + ymu, full_V=P[1], full_A=P[2], full_B=P[3] * ysd ** 2,
                        **{f"pred_{m}": p for m, p in preds.items()})
    print(direction, seed, "reproduction diff", diff, "joint train/val", len(ttr), len(tva),
          {m: round(R42.rmse(p[reg["fault"]] - Y[reg["fault"]]), 2) for m, p in preds.items()}, flush=True)


if __name__ == "__main__":
    D = R42.load()
    step = 0
    dirs = sys.argv[1:] or ["D1", "D2"]  # the two directions are independent and can run in two processes
    for d in dirs:
        for s in (0, 1, 2):
            run(d, s, D, step)
            step += 1
            claude_progress("-n", "s8-rerun-" + "".join(dirs), f"{step}/{3 * len(dirs)}")
    claude_progress("-n", "s8-rerun-" + "".join(dirs), "done", f"{step} runs")
    print("done")
