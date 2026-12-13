"""Amendment 5, execution note: a compiled (numba) implementation of bf_fine.rules with the SAME frame, bin masses,
rules and read-out, computed row by row without large temporaries. It is checked against bf_fine.rules on sampled
cells (selftest below and check_fast48.py) before use; results agree to floating-point rounding."""
import math

import numpy as np
from numba import njit, prange

import bf_fine

LOG2PI_HALF = 0.5 * math.log(2 * math.pi)
SQRT2 = math.sqrt(2.0)


@njit(cache=True)
def _ndtr(z):
    return 0.5 * math.erfc(-z / SQRT2)


@njit(cache=True)
def _masses_row(G, s, lo, hi, nb, lp):
    """lp[k, j]: log Gaussian probability of bin j for source k, normalised on the frame (as bf_fine.masses)."""
    K = G.shape[0]
    w = (hi - lo) / nb
    for k in range(K):
        zprev = (lo - G[k]) / s[k]
        lower_prev = _ndtr(zprev)   # Phi(z) at the previous edge
        upper_prev = _ndtr(-zprev)  # 1 - Phi(z) at the previous edge, without cancellation
        mx = -np.inf
        for j in range(nb):
            e1 = lo + (hi - lo) * (j + 1) / nb
            zcur = (e1 - G[k]) / s[k]
            if zprev >= 0.0:  # upper tail from the symmetric side: no cancellation of numbers close to 1
                upper_cur = _ndtr(-zcur)
                P = upper_prev - upper_cur
                upper_prev = upper_cur
            else:
                lower_cur = _ndtr(zcur)
                P = lower_cur - lower_prev
                lower_prev = lower_cur
                if zcur >= 0.0:
                    upper_prev = _ndtr(-zcur)
            zprev = zcur
            if P > 1e-250:
                v = math.log(max(P, 1e-300))
            else:
                c = lo + (hi - lo) * (j + 0.5) / nb
                zc = (c - G[k]) / s[k]
                v = -0.5 * zc * zc - LOG2PI_HALF + math.log(w / s[k])
            lp[k, j] = v
            if v > mx:
                mx = v
        acc = 0.0
        for j in range(nb):
            acc += math.exp(lp[k, j] - mx)
        lz = mx + math.log(acc)
        for j in range(nb):
            lp[k, j] -= lz


@njit(cache=True)
def _read(L, lo, hi, nb):
    mx = -np.inf
    for j in range(nb):
        if L[j] > mx:
            mx = L[j]
    num = 0.0
    den = 0.0
    for j in range(nb):
        e = math.exp(L[j] - mx)
        num += e * (lo + (hi - lo) * (j + 0.5) / nb)
        den += e
    return num / den


@njit(cache=True)
def _row(G, s, lo, hi, nb, rates, with_deng, out, bad):
    """out[0..2] = dempster, murphy, deng; out[3 + q] = discounted with rates[q]; bad[q] = no singleton mass."""
    K = G.shape[0]
    lp = np.empty((K, nb))
    _masses_row(G, s, lo, hi, nb, lp)
    Pe = np.empty((K, nb))  # exp(lp), computed once
    for k in range(K):
        for j in range(nb):
            Pe[k, j] = math.exp(lp[k, j])
    L = np.empty(nb)
    # Dempster
    for j in range(nb):
        a = 0.0
        for k in range(K):
            a += lp[k, j]
        L[j] = a
    out[0] = _read(L, lo, hi, nb)
    # Murphy: K * (logsumexp_k lp - log K)
    for j in range(nb):
        mx = -np.inf
        for k in range(K):
            if lp[k, j] > mx:
                mx = lp[k, j]
        a = 0.0
        for k in range(K):
            a += math.exp(lp[k, j] - mx)
        L[j] = K * (mx + math.log(a) - math.log(K))  # kept as logsumexp (Pe may underflow where lp is very negative)
    out[1] = _read(L, lo, hi, nb)
    # Deng: credibility from Jousselme distances between Bayesian masses
    if with_deng:
        Gm = np.zeros((K, K))
        for j in range(nb):
            for a1 in range(K):
                pa = Pe[a1, j]
                for b1 in range(a1, K):
                    Gm[a1, b1] += pa * Pe[b1, j]
        for a1 in range(K):
            for b1 in range(a1):
                Gm[a1, b1] = Gm[b1, a1]
        sup = np.zeros(K)
        for a1 in range(K):
            t = 0.0
            for b1 in range(K):
                d2 = 0.5 * (Gm[a1, a1] + Gm[b1, b1] - 2 * Gm[a1, b1])
                t += 1.0 - math.sqrt(max(d2, 0.0))
            sup[a1] = t - 1.0
        ssum = max(sup.sum(), 1e-300)
        for j in range(nb):
            m = 0.0
            for k in range(K):
                m += (sup[k] / ssum) * Pe[k, j]
            L[j] = K * math.log(max(m, 1e-300))
        out[2] = _read(L, lo, hi, nb)
    else:
        out[2] = np.nan
    # Shafer discounting + Dempster, singleton masses prod(1 - r + r p) - prod(1 - r)
    for q in range(rates.shape[0]):
        r = rates[q]
        cst = 0.0
        for k in range(K):
            cst += math.log1p(-r[k])
        qmax = -np.inf
        for j in range(nb):
            a = 0.0
            for k in range(K):
                a += math.log1p(-r[k] + r[k] * Pe[k, j])
            L[j] = a
            if a > qmax:
                qmax = a
        num = 0.0
        den = 0.0
        for j in range(nb):
            wv = math.exp(L[j] - qmax) - math.exp(cst - qmax)
            if wv < 0.0:
                wv = 0.0
            num += wv * (lo + (hi - lo) * (j + 0.5) / nb)
            den += wv
        if den <= 0.0:
            bad[q] = True
            out[3 + q] = np.nan
        else:
            bad[q] = False
            out[3 + q] = num / den


@njit(parallel=True, cache=True)
def _all_rows(G, s, lo, hi, nb, rates, with_deng, out, bad):
    for i in prange(G.shape[0]):
        _row(G[i], s[i], lo[i], hi[i], nb[i], rates[:, i, :], with_deng, out[i], bad[i])


def rules(G, s, rates, refine=1, with_deng=True):
    """Drop-in replacement of bf_fine.rules."""
    n, K = G.shape
    lo, hi, nb, capped = bf_fine.frame(G, s, refine)
    names = list(rates)
    R = np.stack([np.asarray(rates[k], float) for k in names]) if names else np.zeros((0, n, K))
    out = np.empty((n, 3 + len(names)))
    bad = np.zeros((n, max(1, len(names))), np.bool_)
    _all_rows(np.ascontiguousarray(G, float), np.ascontiguousarray(s, float), lo.astype(float), hi.astype(float),
              nb.astype(np.int64), np.ascontiguousarray(R), with_deng, out, bad)
    res = {"dempster": out[:, 0], "murphy": out[:, 1], "deng": out[:, 2]}
    flags = {}
    med = np.median(G, 1)
    for q, name in enumerate(names):
        v = out[:, 3 + q].copy()
        bd = bad[:, q].copy()
        v[bd] = med[bd]
        res[name], flags[name] = v, bd
    return res, flags, dict(nb_median=float(np.median(nb)), nb_max=int(nb.max()), n_capped=int(capped.sum()))


def _selftest():
    rng = np.random.default_rng(2)
    for K in (5, 14):
        G = rng.normal(20, 1, (40, K)); s = rng.uniform(0.2, 20, (40, K))
        G[:, 0] += 50; s[:5, 1] = 52021.0
        rates = {"a": np.clip(rng.uniform(0, 1, (40, K)), 0, 1 - 1e-9), "b": np.full((40, K), 0.3)}
        r1, b1, i1 = bf_fine.rules(G, s, rates)
        r2, b2, i2 = rules(G, s, rates)
        pw = (G / s ** 2).sum(1) / (1 / s ** 2).sum(1)
        e1, e2 = np.abs(r1["dempster"] - pw).max(), np.abs(r2["dempster"] - pw).max()
        print(K, "max |Dempster - closed form|: bf_fine", e1, "bf_fast", e2)
        assert e2 <= e1 + 1e-9
        for k in r1:
            print("   ", k, "max |bf_fast - bf_fine|", float(np.nanmax(np.abs(r1[k] - r2[k]))))
        assert i1 == i2
    print("bf_fast selftest ok")


if __name__ == "__main__":
    _selftest()
