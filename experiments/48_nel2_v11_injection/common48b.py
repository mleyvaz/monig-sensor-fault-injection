"""Exp. 48b/48c (amendment 4): the exp. 48 rules unchanged, plus validation-calibrated agreement discounting and the
fixed-mass decomposition, and per-row dumps. Imports exp. 48 code so that the original rules are computed by the
same functions (reproduction gate in 4.1)."""
import json
import os
import tempfile
import zipfile

import numpy as np

import bf
from common48 import HERE, OUT, core_rules, summ

OUTB = OUT / "48b"
OUTC = OUT / "48c"
for _d in (OUTB, OUTC):
    _d.mkdir(exist_ok=True)

NIG_ALL = True  # amendment 4.1: per-source G, nu, alpha, beta dumped for every cell (float32; float64 for the 4.3 settings)
NIG_SETTINGS = {("step", 10), ("maj_step", 5)}  # float64 dumps (grid diagnostics, 4.3)


def val_scale(Gva):
    """Amendment 4.2: c_k = 95th percentile of the agreement distance over validation rows."""
    return np.quantile(bf.agreement_distance(Gva), 0.95, axis=0)


def _disc(G, V, A, B, sd, rs):
    """Shafer discounting with each rate array in rs (list of (n, K)) on Gaussian masses of sd (n, K), then Dempster
    (bf.py functions; masses computed once per sd). Returns a list of (prediction, fallback flags)."""
    outs = [(np.empty(len(G)), np.zeros(len(G), bool)) for _ in rs]
    for i in range(0, len(G), 512):
        sl = slice(i, i + 512)
        c, P = bf.bayes_masses(G[sl], V[sl], A[sl], B[sl], sd=sd[sl])
        for (o, b), r in zip(outs, rs):
            v, bad = bf.dempster_discounted(c, P, r[sl])
            v[bad] = np.median(G[sl][bad], 1)
            o[sl], b[sl] = v, bad
    return outs


def rules_b(G, V, A, B, OOD, thr, hw, scale, scale_val):
    """Returns predictions (exp. 48 rules + amendment 4 codes), gate keep mask, and validity flags per rule."""
    out, keep, nbad = core_rules(G, V, A, B, OOD, thr, hw, scale)
    gate_none = ~(OOD <= thr[None, :]).any(1)
    s_self = bf.predictive_sd(V, A, B)
    s_fix = np.ascontiguousarray(np.broadcast_to(hw[None, :] / 1.96, G.shape))
    s_cw = np.full(G.shape, np.median(hw) / 1.96)
    r_test, r_val = bf.agree_rates(G, scale), bf.agree_rates(G, scale_val)
    r_stat = np.ascontiguousarray(np.broadcast_to(np.minimum(1.0, np.median(hw) / hw)[None, :], G.shape)).clip(0.0, 1 - 1e-9)
    invalid = {"gate_median": gate_none}
    (_, invalid["DS_agree"]), (out["DS_agree_val"], invalid["DS_agree_val"]) = _disc(G, V, A, B, s_self, [r_test, r_val])
    (_, invalid["DSfix_agree"]), (out["DSfix_agree_val"], invalid["DSfix_agree_val"]), (out["DSstat"], invalid["DSstat"]) =         _disc(G, V, A, B, s_fix, [r_test, r_val, r_stat])
    ((out["DScw_agree_val"], invalid["DScw_agree_val"]),) = _disc(G, V, A, B, s_cw, [r_val])
    return out, keep, nbad, invalid


class Dumper:
    """Per-cell summaries (as exp. 48 Recorder, plus tails and validity) and per-row arrays (amendment 4.1)."""

    def __init__(self):
        # per-row arrays are streamed to a temporary zip (npz layout) as each cell is stored, so memory stays flat;
        # index i = insertion order, recorded in "keys" (consumers always map through "keys")
        self.cells, self.base = [], []
        fd, self._tmp = tempfile.mkstemp(suffix=".npz.part", dir=HERE / "results")
        os.close(fd)
        self._zf = zipfile.ZipFile(self._tmp, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True)
        self._keys = []

    def _write(self, name, a):
        with self._zf.open(name + ".npy", "w", force_zip64=True) as f:
            np.lib.format.write_array(f, np.asanyarray(a), allow_pickle=False)

    @staticmethod
    def _extra(pred, y, invalid, tau):
        e = {k: np.abs(v - y) for k, v in pred.items()}
        ex = {}
        for k, v in e.items():
            bad = invalid.get(k, np.zeros(len(y), bool)) | ~np.isfinite(pred[k])
            above = v > tau
            run, best = 0, 0
            for a in above:
                run = run + 1 if a else 0
                best = max(best, run)
            ex[k] = dict(p95=float(np.quantile(v, 0.95)), max=float(v.max()), valid=float(1 - bad.mean()),
                         within_tau=float(1 - above.mean()), longest_above_tau=int(best))
        return ex

    def _store(self, key, pred, y, G, V, A, B, keep, mask, day, full_nig):
        w = V / V.sum(1, keepdims=True)
        d = {"y": y.astype(np.float32), "G": G.astype(np.float32), "w": w.astype(np.float32), "keep": keep,
             "mask": mask, "day": np.asarray(day)}
        for k, v in pred.items():
            d["p_" + k] = v.astype(np.float32)
        if full_nig:
            d.update(V=V.astype(np.float64), A=A.astype(np.float64), B=B.astype(np.float64), Gd=G.astype(np.float64))
        elif NIG_ALL:
            d.update(V32=V.astype(np.float32), A32=A.astype(np.float32), B32=B.astype(np.float32))
        if key in self._keys:
            raise ValueError(f"duplicate dump key {key}")
        i = len(self._keys)
        for f, a in d.items():
            self._write(f"{i}/{f}", a)
        self._keys.append(key)

    def add_base(self, run, win, pred, y, G, V, A, B, keep, invalid, tau, day):
        r, m = summ(pred, y)
        self.base.append(dict(run=run, win=win, rmse=r, medae=m, extra=self._extra(pred, y, invalid, tau),
                              clean_reject_any=float((~keep).any(1).mean()),
                              clean_reject_src=(~keep).mean(0).tolist()))
        self._store(f"{run}|{win}|base", pred, y, G, V, A, B, keep, np.ones(len(y), bool), day, True)

    def add(self, run, win, typ, m, units, sign, pred, y, G, V, A, B, V0, keep, invalid, nbad, tau, mask, day, w0):
        r, me = summ(pred, y)
        lognu = np.log(V[:, units]) - np.log(V0[:, units])  # (L, n_units)
        per_src = np.median(lognu, 0)
        lm = lognu[mask] if mask.any() else lognu
        w1 = V / V.sum(1, keepdims=True)
        self.cells.append(dict(
            run=run, win=win, type=typ, m=m, units=list(map(int, units)), sign=float(sign), rmse=r, medae=me,
            extra=self._extra(pred, y, invalid, tau),
            lognu_med=float(np.median(lognu)), lognu_neg_share=float(np.mean(lognu < 0)),
            lognu_med_altered=float(np.median(lm)), lognu_src_med=per_src.tolist(),
            nu_down_cell=bool(np.median(per_src) < 0), nu_down_src_share=float(np.mean(per_src < 0)),
            w_before=float(np.median(w0[:, units].sum(1))), w_after=float(np.median(w1[:, units].sum(1))),
            w_after_altered=float(np.median(w1[mask][:, units].sum(1))) if mask.any() else None,
            inj_abs_resid=float(np.median(np.abs(G[:, units] - y[:, None]))),
            inj_abs_resid_altered=float(np.median(np.abs(G[mask][:, units] - y[mask, None]))) if mask.any() else None,
            gate_rate=float(np.mean(~keep[:, units])),
            gate_rate_altered=float(np.mean(~keep[mask][:, units])) if mask.any() else None,
            n_bf_fallback=int(nbad), n_invalid={k: int(v.sum()) for k, v in invalid.items()}))
        self._store(f"{run}|{win}|{typ}|{m}|{'-'.join(map(str, units))}", pred, y, G, V, A, B, keep, mask, day,
                    (typ, m) in NIG_SETTINGS)

    def save(self, stem, info):
        (stem.parent / (stem.name + ".json")).write_text(json.dumps({"info": info, "base": self.base,
                                                                      "cells": self.cells}))
        self._write("keys", np.array(self._keys))
        self._zf.close()
        os.replace(self._tmp, stem.parent / (stem.name + "_rows.npz"))
