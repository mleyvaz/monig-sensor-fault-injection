"""Exp. 48 shared code: windows, fault injection, rules, per-cell summaries (PREREGISTRO_v11.md)."""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAIN = Path(os.environ.get("NEL_MAIN", HERE.parents[1]))  # root of the earlier release (DOI 10.5281/zenodo.23903050): data, nel/, exp. 20/46/47
E46, E47 = MAIN / "experiments/46_nel2_v9_review_reanalysis", MAIN / "experiments/47_nel2_v10"
sys.path.insert(0, str(MAIN))
sys.path.insert(0, str(E46))
sys.path.insert(0, str(HERE))
from nel.typed_fusion import monig_fuse  # noqa: E402
from common import brooks_iyengar  # noqa: E402  (exp. 46)
import bf  # noqa: E402

EXPLORATORY_FIXED_SD = True
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
MS = (2, 5, 10)
SINGLE = [("step", m) for m in MS] + [("spikes", m) for m in MS] + [("drift", m) for m in MS] + [("stuck", 0)]
MAJOR = [("maj_step", 5), ("maj_drift", 5)]
CORE = ("MoNIG", "mean", "median", "huber", "gate_median", "brooks_iyengar", "DS_dempster", "DS_agree", "DS_murphy",
        "DS_deng")


def huber(G, k=1.345, it=50):
    mu = np.median(G, 1)
    s = 1.4826 * np.median(np.abs(G - mu[:, None]), 1) + 1e-9
    for _ in range(it):
        r = (G - mu[:, None]) / s[:, None]
        w = np.minimum(1.0, k / np.maximum(np.abs(r), 1e-12))
        mu = (w * G).sum(1) / w.sum(1)
    return mu


def choose_windows(ok_start, L, W, rng, exclude=()):
    starts = np.where(ok_start)[0]
    chosen = []
    for s in rng.permutation(starts):
        if all(abs(s - c) >= L for c in list(chosen) + list(exclude)):
            chosen.append(int(s))
        if len(chosen) == W:
            break
    return sorted(chosen), len(starts)


def agree_scale(G_all, mask_out):
    """c_k = 95th percentile of |G_k - median of the others| over test rows outside every injection window."""
    return np.quantile(bf.agreement_distance(G_all[mask_out]), 0.95, axis=0)


def core_rules(G, V, A, B, OOD, thr, hw, scale):
    keep = OOD <= thr[None, :]
    keep[~keep.any(1)] = True
    out = {"MoNIG": monig_fuse(G, V, A, B)["loc"], "mean": G.mean(1), "median": np.median(G, 1), "huber": huber(G),
           "gate_median": np.nanmedian(np.where(keep, G, np.nan), 1), "brooks_iyengar": brooks_iyengar(G, hw)}
    b, nbad = bf.all_bf(G, V, A, B, scale)
    out.update(b)
    if EXPLORATORY_FIXED_SD:  # amendment 3 (post hoc, exploratory): masses with fixed validation-error sd per source
        b2, _ = bf.all_bf(G, V, A, B, scale, sd=hw[None, :] / 1.96, prefix="DSfix")
        out.update(b2)
    return out, keep, nbad


def inject(x, typ, m, sd, sign, spk):
    """x: raw inputs (L, d) of one source; feature 0 is perturbed."""
    x = x.copy()
    L = len(x)
    d = sign * m * sd
    if typ in ("step", "maj_step"):
        x[:, 0] += d
    elif typ == "spikes":
        x[spk, 0] += d
    elif typ in ("drift", "maj_drift"):
        x[:, 0] += d * np.arange(1, L + 1) / L
    elif typ == "stuck":
        x[:, 0] = x[0, 0]
    else:
        raise ValueError(typ)
    return x


def summ(pred, y):
    e = {k: np.abs(v - y) for k, v in pred.items()}
    return ({k: float(np.sqrt(np.mean(v ** 2))) for k, v in e.items()}, {k: float(np.median(v)) for k, v in e.items()})


class Recorder:
    def __init__(self):
        self.cells, self.base = [], []

    def add_base(self, run, win, pred, y):
        r, m = summ(pred, y)
        self.base.append(dict(run=run, win=win, rmse=r, medae=m))

    def add(self, run, win, typ, m, units, pred, y, lognu, gate_fired, nbad):
        r, me = summ(pred, y)
        self.cells.append(dict(run=run, win=win, type=typ, m=m, units=list(map(int, units)), rmse=r, medae=me,
                               lognu_med=float(np.median(lognu)), lognu_neg_share=float(np.mean(lognu < 0)),
                               gate_rate=float(np.mean(gate_fired)), n_bf_fallback=int(nbad)))
