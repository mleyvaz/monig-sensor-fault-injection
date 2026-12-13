"""Exp. 47, amendment 2: RELIABLE-BA on Intel trained on the DER training rows (in-sample expert scores, like MoNIG with
the published objective), validated on the clean validation days.   python intel_rba_trainrows.py <target>
-> results/intelextra/rbatr_intel_<target>_o<origin>_seed<seed>.npz"""
import sys
import time

import numpy as np

import intel_train as IT
from common47 import E46, predict_rba, train_rba

r16, r20, K = IT.r16, IT.r20, IT.K


def main(t):
    df, locs = IT.load_df()
    tab, sources = IT.r17.build(df, locs, int(t))
    Vd = tab[[f"valid{k}" for k in range(K)]].astype(bool).to_numpy()
    feat = lambda k: tab[[f"temperature{k}", f"humidity{k}", f"light{k}"]].to_numpy(float)  # noqa: E731
    y, day, ep = tab["y"].to_numpy(float), tab["day"].to_numpy(), tab.index.to_numpy()
    for o in (0, 1, 2):
        dv, dt = r20.ORIGINS[o]
        tr, va, te = (day < dv) & Vd.all(1), (day >= dv) & (day < dt) & Vd.all(1), day >= dt
        Xs = [r20.standardise(feat(k), tr) for k in range(K)]
        for seed in (0, 1, 2):
            path = IT.OUT / f"rbatr_intel_{t}_o{o}_seed{seed}.npz"
            if path.exists():
                continue
            t0 = time.time()
            rows = np.load(E46 / f"results/rows/intel_{t}_o{o}_seed{seed}.npz", allow_pickle=True)
            rng = np.random.default_rng(seed)
            idx = np.where(tr)[0]
            if len(idx) > 5000:
                idx = rng.choice(idx, 5000, replace=False)
            der = [r16.train(X[idx], y[idx], seed * 10 + k, 200, 512) for k, X in enumerate(Xs)]
            G = r16.predict(der, [X[te] for X in Xs])[0]
            assert np.max(np.abs(G - rows["G"])) < 1e-6
            ym, ys = float(np.mean(y[idx])), float(np.std(y[idx]))
            a = np.sort(idx)[:3500] if len(idx) > 3500 else np.sort(idx)
            rs = np.random.default_rng(47200 + 10 * o + seed + int(t))
            a = np.sort(rs.choice(idx, min(len(idx), 3500), replace=False))
            b = np.where(va)[0]
            b = b[np.argsort(ep[b], kind="stable")]
            if len(b) > 1500:
                b = np.sort(rs.choice(b, 1500, replace=False))
            S = lambda ii: (r16.predict(der, [X[ii] for X in Xs])[0] - ym) / ys  # noqa: E731
            C = lambda ii: np.concatenate([X[ii] for X in Xs], 1)  # noqa: E731
            R = train_rba(S(a), C(a), (y[a] - ym) / ys, S(b), C(b), (y[b] - ym) / ys, 47000 + 1000 * seed + 10 * o + int(t) + 7)
            ii = np.where(te)[0]
            mu, r, nu = predict_rba(R, (G - ym) / ys, C(ii))
            np.savez_compressed(path, pred=mu * ys + ym, r=r.astype(np.float32), nu=nu.astype(np.float32), n_train=len(a),
                                n_val=len(b), val_mae=R["val_mae"] * ys, best_epoch=R["best_epoch"])
            print(t, o, seed, len(a), len(b), R["val_mae"] * ys, R["best_epoch"], f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
