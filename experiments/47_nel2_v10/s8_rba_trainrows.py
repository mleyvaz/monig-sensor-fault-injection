"""Exp. 47, amendment 4: RELIABLE-BA on SensEURCity trained on the training rows of "MoNIG full" (in-sample expert
scores), validated on its validation rows; uses the DER states saved by s8_train.py.   python s8_rba_trainrows.py D1|D2 [seeds]
-> results/s8extra/rbatr_s8_<dir>_seed<s>.npz"""
import sys
import time

import numpy as np
import torch

import inject as INJ
from common47 import E46, predict_rba, train_rba

R42, r16, UNITS, K, HERE = INJ.R42, INJ.r16, INJ.UNITS, INJ.K, INJ.HERE


def run(direction, seed, D):
    path = HERE / f"results/s8extra/rbatr_s8_{direction}_seed{seed}.npz"
    if path.exists():
        return
    t0 = time.time()
    S = torch.load(HERE / f"results/models/s8_{direction}_seed{seed}.pt", weights_only=False)
    der = []
    for st in S["der"]:
        m = r16.DER(5)
        m.load_state_dict(st)
        m.eval()
        der.append(m)
    tr_ph = 1 if direction == "D1" else 2
    joint = None
    for u in UNITS:
        d = D[u]
        ok = (d["phase"] == tr_ph) & ~d["anyflag"] & np.isfinite(d["X"]).all(1)
        joint = set(d["t"][ok]) if joint is None else joint & set(d["t"][ok])
    tj = np.array(sorted(joint))
    n_va = int(0.2 * len(tj))
    tva, ttr = tj[-n_va:], tj[:-n_va]
    rs = np.random.default_rng(47200 + seed + (0 if direction == "D1" else 100))
    ttr = np.sort(rs.choice(ttr, min(len(ttr), 3500), replace=False))
    tva = np.sort(rs.choice(tva, min(len(tva), 1500), replace=False))

    def design(tt):
        Zs, y = [], None
        for k, u in enumerate(UNITS):
            d = D[u]
            ii = np.searchsorted(D[u]["t"], tt)
            Zs.append((d["X"][ii] - S["stats"][k][0]) / S["stats"][k][1])
            if y is None:
                y = (d["y"][ii] - S["ymu"]) / S["ysd"]
        G = r16.predict(der, Zs)[0]
        return G, np.concatenate(Zs, 1), y

    Gtr, Ctr, ytr = design(ttr)
    Gva, Cva, yva = design(tva)
    R = train_rba(Gtr, Ctr, ytr, Gva, Cva, yva, 47000 + 1000 * seed + (0 if direction == "D1" else 500) + 7)
    rows = np.load(E46 / f"results/rows/s8_{direction}_seed{seed}.npz", allow_pickle=True)
    Gte, Cte, _ = design(rows["t"])
    assert np.max(np.abs(Gte * S["ysd"] + S["ymu"] - rows["G"])) < 1e-6
    mu, r, nu = predict_rba(R, Gte, Cte)
    torch.save({"state": R["model"].state_dict(), "cm": R["cm"], "cs": R["cs"]}, HERE / f"results/models/rbatr_s8_{direction}_seed{seed}.pt")
    np.savez_compressed(path, pred=mu * S["ysd"] + S["ymu"], r=r.astype(np.float32), nu=nu.astype(np.float32),
                        n_train=len(ttr), n_val=len(tva), val_mae=R["val_mae"] * S["ysd"], best_epoch=R["best_epoch"])
    print(direction, seed, len(ttr), len(tva), R["val_mae"] * S["ysd"], R["best_epoch"], f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    D = R42.load()
    for s in [int(x) for x in sys.argv[2:]] or [0, 1, 2]:
        run(sys.argv[1], s, D)
