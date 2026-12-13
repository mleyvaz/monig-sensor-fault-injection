"""Exp. 47: retrain the per-source DER networks of the 27 Intel runs of exp. 20/43/46 (same data build, splits and seeds;
must reproduce exp. 46's per-source outputs), keep the clean validation residuals (Task 1: q99) and train RELIABLE-BA
(official code; Task 3) in two variants.   python intel_train.py <target> [origins...]
->  results/intelextra/intel_<target>_o<origin>_seed<seed>.npz"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common47 import E46, ROOT, claude_progress, predict_rba, train_rba

torch.set_num_threads(3)
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("r20", ROOT / "experiments/20_nel2_revision2/run.py")
r20 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r20)
r16, r17, K = r20.r16, r20.r17, r20.K
OUT = HERE / "results/intelextra"
OUT.mkdir(parents=True, exist_ok=True)


def load_df():
    data = ROOT / "data" / "raw" / "intellab"
    cols = ["date", "time", "epoch", "moteid", "temperature", "humidity", "light", "voltage"]
    df = pd.read_csv(data / "data.txt.gz", sep=r"\s+", header=None, names=cols, on_bad_lines="skip", compression="gzip",
                     dtype={"date": str, "time": str})
    df = df.dropna(subset=["epoch", "moteid", "temperature", "humidity", "light", "voltage"])
    df = df[(df["moteid"] >= 1) & (df["moteid"] <= 54)]
    df["moteid"], df["epoch"] = df["moteid"].astype(int), df["epoch"].astype(int)
    df["ts"] = pd.to_datetime(df["date"] + " " + df["time"], errors="coerce")
    df = df.dropna(subset=["ts"])
    df["day"] = (df["ts"] - df["ts"].min()).dt.days
    df["valid"] = (df["temperature"] >= 5) & (df["temperature"] <= 50) & (df["voltage"] >= 2.3)
    locs = pd.read_csv(data / "mote_locs.txt", sep=r"\s+", header=None, names=["moteid", "x", "y"]).set_index("moteid")
    return df, locs


def main(t, origins):
    df, locs = load_df()
    tab, sources = r17.build(df, locs, int(t))
    Vd = tab[[f"valid{k}" for k in range(K)]].astype(bool).to_numpy()
    feat = lambda k: tab[[f"temperature{k}", f"humidity{k}", f"light{k}"]].to_numpy(float)  # noqa: E731
    y = tab["y"].to_numpy(float)
    day = tab["day"].to_numpy()
    for o in origins:
        dv, dt = r20.ORIGINS[o]
        tr = (day < dv) & Vd.all(1)
        va = (day >= dv) & (day < dt) & Vd.all(1)
        vall = (day >= dv) & (day < dt)
        te = day >= dt
        Xs = [r20.standardise(feat(k), tr) for k in range(K)]
        for seed in (0, 1, 2):
            path = OUT / f"intel_{t}_o{o}_seed{seed}.npz"
            if path.exists():
                continue
            t0 = time.time()
            bar = (f"exp47-intel-{t}", f"o{o} seed {seed}")
            rows = np.load(E46 / f"results/rows/intel_{t}_o{o}_seed{seed}.npz", allow_pickle=True)
            rng = np.random.default_rng(seed)
            idx = np.where(tr)[0]
            if len(idx) > 5000:
                idx = rng.choice(idx, 5000, replace=False)
            claude_progress("-n", bar[0], bar[1] + " DER")
            der = [r16.train(X[idx], y[idx], seed * 10 + k, 200, 512) for k, X in enumerate(Xs)]
            Gv = r16.predict(der, [X[va] for X in Xs])[0]
            vres = np.abs(Gv - y[va][:, None])
            hw = np.quantile(vres, 0.95, axis=0)
            G, V, A, B = r16.predict(der, [X[te] for X in Xs])
            rep = {"G_maxabs": float(np.max(np.abs(G - rows["G"]))), "V_maxrel": float(np.max(np.abs(V / rows["V"] - 1))),
                   "hw_maxabs": float(np.max(np.abs(hw - rows["hw"])))}
            ym, ys = float(np.mean(y[idx])), float(np.std(y[idx]))
            out = {}
            C_te = np.concatenate([X[te] for X in Xs], 1)
            for variant, msk in (("clean", va), ("all", vall)):
                ii = np.where(msk)[0]
                ii = ii[np.argsort(tab.index.to_numpy()[ii], kind="stable")]  # chronological (epoch)
                Sr = (r16.predict(der, [X[ii] for X in Xs])[0] - ym) / ys
                Cr = np.concatenate([X[ii] for X in Xs], 1)
                yr = (y[ii] - ym) / ys
                ntr = int(0.7 * len(ii))
                rs = np.random.default_rng(47100 + 10 * o + seed + int(t))
                a = np.sort(rs.choice(ntr, min(ntr, 3500), replace=False))
                b = ntr + np.sort(rs.choice(len(ii) - ntr, min(len(ii) - ntr, 1500), replace=False))
                claude_progress("-n", bar[0], bar[1] + f" RBA-{variant}")
                R = train_rba(Sr[a], Cr[a], yr[a], Sr[b], Cr[b], yr[b], 47000 + 1000 * seed + 10 * o + int(t))
                mu, r, nu = predict_rba(R, (G - ym) / ys, C_te)
                out.update({f"rba_{variant}_pred": mu * ys + ym, f"rba_{variant}_r": r.astype(np.float32),
                            f"rba_{variant}_nu": nu.astype(np.float32), f"rba_{variant}_n_rows": len(ii),
                            f"rba_{variant}_n_flag_rows": int((~Vd[ii]).any(1).sum()),
                            f"rba_{variant}_val_mae": R["val_mae"] * ys, f"rba_{variant}_best_epoch": R["best_epoch"]})
            np.savez_compressed(path, q99=np.quantile(vres, 0.99, axis=0), q999=np.quantile(vres, 0.999, axis=0), hw=hw,
                                vres=vres.astype(np.float32), rep=json.dumps(rep), sources=np.array(sources), **out)
            print(t, o, seed, rep, {k: v for k, v in out.items() if np.isscalar(v)}, f"{time.time() - t0:.0f}s", flush=True)
    claude_progress("-n", f"exp47-intel-{t}", "done")


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2:]] or [0, 1, 2])
