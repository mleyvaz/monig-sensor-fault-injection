"""Exp. 46: rerun of the 27 Intel runs of experiments 20/43 (wrapping experiment 20's pipeline unchanged; same seeds)
saving what they did not save (per-source outputs, test day of each row, gate mask) and adding two rules
(Brooks-Iyengar; MoNIG trained end-to-end with the published objective). Every fault-row RMSE recorded by experiment
43 must be reproduced.   python intel_run.py   ->  results/rows/intel_<target>_o<origin>_seed<seed>.npz"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from common import brooks_iyengar, claude_progress, huber_rows, predict_monig_full, train_monig_full

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("r20", ROOT / "experiments/20_nel2_revision2/run.py")
r20 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r20)
r19 = r20.r19
ROWS = HERE / "results/rows"
ROWS.mkdir(parents=True, exist_ok=True)
r20.OUT = HERE / "results/intel_json"
r20.OUT.mkdir(parents=True, exist_ok=True)
E43 = ROOT / "experiments/43_intel_direct_comparisons/results"
_fit, _fuse20, _evaluate, _predict_all = r20.fit_and_fuse, r20.fuse20, r20.evaluate, r19.predict_all
S = {"n": 0}
ONLY = sys.argv[1:]  # optional: target motes to run in this process (the targets are independent runs)
NRUN = 9 * len(ONLY) if ONLY else 27
BAR = "intel-rerun" + ("-" + "-".join(ONLY) if ONLY else "")


class _Json:
    """experiment 20 reads the list of targets from a recorded summary; restrict it to this process's targets."""
    dumps = staticmethod(json.dumps)

    @staticmethod
    def loads(s):
        d = json.loads(s)
        if ONLY and isinstance(d, dict) and "targets" in d:
            d["targets"] = [t for t in d["targets"] if str(t) in ONLY]
        return d


r20.json = _Json


def fit46(Xtr, ytr, Xva, yva, Xte, seed, epochs, yscale=(0.0, 1.0)):
    out = _fit(Xtr, ytr, Xva, yva, Xte, seed, epochs, yscale)
    models = out[0]
    Gv = _predict_all(models, Xva, yscale)[0]
    S["hw"] = np.quantile(np.abs(Gv - np.asarray(yva)[:, None]), 0.95, axis=0)
    ym, ys = float(np.mean(ytr)), float(np.std(ytr))
    S["ysc"] = (ym, ys)
    S["full"], S["full_val"] = train_monig_full(Xtr, (ytr - ym) / ys, Xva, (np.asarray(yva) - ym) / ys, 46000 + seed,
                                                tag=(BAR, f"run {S['n'] + 1}/{NRUN} MoNIG full"))
    return out


def predict46(models, Xs, yscale=(0.0, 1.0)):
    S["X"] = Xs
    return _predict_all(models, Xs, yscale)


def fuse46(P, ood, thr, c):
    F, Q, M = _fuse20(P, ood, thr, c)
    S["last"] = (P, ood, thr)
    return F, Q, M


def evaluate46(Fv, Qv, yv, Ft, Qt, P, ood, yt, regimes, faulty, seed, block=None):
    R = _evaluate(Fv, Qv, yv, Ft, Qt, P, ood, yt, regimes, faulty, seed, block)
    G, V, A, B = P[:4]
    thr = S["last"][2]
    keep = ood <= thr[None, :]
    keep[~keep.any(1)] = True
    preds = {k: v[0] for k, v in Ft.items()}
    preds["gate_huber"] = huber_rows(G, keep)
    preds["median"] = np.median(G, 1)
    preds["brooks_iyengar"] = brooks_iyengar(G, S["hw"])
    ym, ys = S["ysc"]
    loc, Pf = predict_monig_full(S["full"], S["X"])
    preds["MoNIG_full"] = loc * ys + ym
    S["n"] += 1
    S["cur"].append(dict(seed=seed, y=yt, day=block, faulty=faulty, G=G, V=V, A=A, B=B, gvar=P[5], ood=ood, thr=thr, keep=keep,
                         hw=S["hw"], full_val_l1=S["full_val"] * ys, full_G=Pf[0] * ys + ym, full_V=Pf[1], full_A=Pf[2],
                         full_B=Pf[3] * ys ** 2, **{f"reg_{k}": v for k, v in regimes.items()},
                         **{f"pred_{k}": v for k, v in preds.items()}))
    claude_progress("-n", BAR, f"{S['n']}/{NRUN}")
    return R


r20.fit_and_fuse, r20.fuse20, r20.evaluate, r19.predict_all = fit46, fuse46, evaluate46, predict46

if __name__ == "__main__":
    # run_intel writes one JSON per target x origin; rows are flushed when that JSON appears
    S["cur"] = []
    r20.run_intel()
    # run_intel processes cells in a fixed order with seeds 0,1,2: split the collected rows by cell
    cells = sorted((p for p in r20.OUT.glob("intel_*.json") if not ONLY or p.stem.split("_")[1] in ONLY),
                   key=lambda p: p.stat().st_mtime)
    assert len(S["cur"]) == 3 * len(cells) == NRUN, (len(S["cur"]), len(cells))
    worst = 0.0
    for j, p in enumerate(cells):
        new = json.loads(p.read_text())["per_seed"]
        ref = json.loads((E43 / p.name).read_text())["per_seed"]
        for s in range(3):
            row = S["cur"][3 * j + s]
            assert row["seed"] == s == new[s]["seed"] == ref[s]["seed"]
            for m, v in ref[s]["rmse"].items():
                if m in new[s]["rmse"]:
                    for g in ("fault", "clean", "inrange_fault"):
                        if g in v:
                            worst = max(worst, abs(v[g] - new[s]["rmse"][m][g]))
            fa = row["reg_fault"]
            for m in ("gate_median", "MoNIG", "TCF", "gate_MoNIG", "huber", "gate_huber"):
                worst = max(worst, abs(float(np.sqrt(np.mean((row[f"pred_{m}"][fa] - row["y"][fa]) ** 2))) - ref[s]["rmse"][m]["fault"]))
            np.savez_compressed(ROWS / f"{p.stem}_seed{s}.npz", reproduction_checked=True,
                                **{k: v for k, v in row.items() if k != "seed"})
    (HERE / f"results/intel_reproduction{'_' + '_'.join(ONLY) if ONLY else ''}.json").write_text(
        json.dumps({"max_abs_diff_vs_exp43": worst, "runs": NRUN}))
    assert worst < 1e-9, worst
    claude_progress("-n", BAR, "done", f"{NRUN} runs")
    print("done; max abs diff vs experiment 43:", worst)
