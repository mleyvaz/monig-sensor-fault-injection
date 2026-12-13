"""Exp. 48: belief-function fusion rules on per-source NIG outputs (definitions in PREREGISTRO_v11.md, section 5).
All functions take arrays of shape (n, K) and return a point estimate of shape (n,)."""
import numpy as np
from scipy.special import logsumexp, ndtr

NB = 256


def predictive_sd(V, A, B):
    return np.sqrt(B * (1.0 + V) / (V * (A - 1.0)))


def bayes_masses(G, V, A, B, nb=NB, sd=None):
    """Per-row frame of nb equal bins on [min(G-4s), max(G+4s)]; Gaussian bin probabilities per source, returned in
    the LOG domain (amendment 1: no floor). Far-tail bins whose probability underflows use log density x width.
    Returns centres (n, nb) and logP (n, K, nb), each logP[i, k] normalised on the frame."""
    s = predictive_sd(V, A, B) if sd is None else np.broadcast_to(sd, G.shape)
    lo, hi = (G - 4 * s).min(1), (G + 4 * s).max(1)
    edges = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, nb + 1)[None, :]
    c = 0.5 * (edges[:, 1:] + edges[:, :-1])
    w = (hi - lo) / nb
    z = (edges[:, None, :] - G[:, :, None]) / s[:, :, None]
    P = np.diff(ndtr(z), axis=2)
    zc = (c[:, None, :] - G[:, :, None]) / s[:, :, None]
    approx = -0.5 * zc ** 2 - 0.5 * np.log(2 * np.pi) + np.log(w[:, None, None] / s[:, :, None])
    with np.errstate(divide="ignore"):
        logP = np.where(P > 1e-250, np.log(np.maximum(P, 1e-300)), approx)
    logP -= logsumexp(logP, axis=2, keepdims=True)
    return c, logP


def _read(c, logm):
    logm = logm - logm.max(1, keepdims=True)
    w = np.exp(logm)
    return (w * c).sum(1) / w.sum(1)


def dempster(c, logP):
    return _read(c, logP.sum(1))


def murphy(c, logP):
    K = logP.shape[1]
    return _read(c, K * (logsumexp(logP, axis=1) - np.log(K)))


def deng(c, logP):
    K = logP.shape[1]
    P = np.exp(logP)
    sq = (P ** 2).sum(2)
    D = np.sqrt(np.maximum(0.5 * (sq[:, :, None] + sq[:, None, :] - 2 * np.matmul(P, P.transpose(0, 2, 1))), 0.0))  # Jousselme, Bayesian masses
    sup = (1.0 - D).sum(2) - 1.0  # minus the diagonal (similarity 1)
    crd = sup / np.maximum(sup.sum(1, keepdims=True), 1e-300)
    m = (crd[:, :, None] * P).sum(1)
    return _read(c, K * np.log(np.maximum(m, 1e-300)))


def agreement_distance(G):
    n, K = G.shape
    d = np.empty_like(G)
    for k in range(K):
        d[:, k] = np.abs(G[:, k] - np.median(np.delete(G, k, axis=1), 1))
    return d


def agree_rates(G, scale):
    r = np.exp(-0.5 * (agreement_distance(G) / scale[None, :]) ** 2)
    return np.clip(r, 0.0, 1 - 1e-9)


def dempster_discounted(c, logP, r):
    """Shafer discounting with rates r (n, K), then Dempster; singleton masses
    prod_k (1 - r_k + r_k p_k(b)) - prod_k (1 - r_k), computed in the log domain."""
    q = np.log1p(-r[:, :, None] + r[:, :, None] * np.exp(logP)).sum(1)  # (n, nb)
    cst = np.log1p(-r).sum(1)  # (n,)
    qmax = q.max(1, keepdims=True)
    w = np.exp(q - qmax) - np.exp(cst[:, None] - qmax)
    w = np.maximum(w, 0.0)
    bad = w.sum(1) <= 0  # every source fully discounted: no singleton mass; fall back to the plain median of G
    out = np.empty(len(c))
    ok = ~bad
    out[ok] = (w[ok] * c[ok]).sum(1) / w[ok].sum(1)
    return out, bad


def all_bf(G, V, A, B, scale, chunk=512, sd=None, prefix="DS"):
    """sd=None: masses from each source's self-reported NIG predictive variance (pre-registered).
    sd given (per source): fixed Gaussian masses with that sd (exploratory variant, amendment 3)."""
    out = {f"{prefix}_{k}": np.empty(len(G)) for k in ("dempster", "agree", "murphy", "deng")}
    nbad = 0
    for i in range(0, len(G), chunk):
        sl = slice(i, i + chunk)
        c, P = bayes_masses(G[sl], V[sl], A[sl], B[sl], sd=sd)
        out[f"{prefix}_dempster"][sl] = dempster(c, P)
        out[f"{prefix}_murphy"][sl] = murphy(c, P)
        out[f"{prefix}_deng"][sl] = deng(c, P)
        r = agree_rates(G[sl], scale)
        v, bad = dempster_discounted(c, P, r)
        v[bad] = np.median(G[sl][bad], 1)
        nbad += int(bad.sum())
        out[f"{prefix}_agree"][sl] = v
    return out, nbad


def _selftest():
    rng = np.random.default_rng(0)
    n, K = 4, 5
    G = np.zeros((n, K)); V = np.full((n, K), 2.0); A = np.full((n, K), 3.0); B = np.full((n, K), 1.0)
    # 1) identical sources: every rule returns their common location
    o, _ = all_bf(G + 3.0, V, A, B, np.ones(K))
    for k, v in o.items():
        assert np.allclose(v, 3.0, atol=0.05), (k, v)
    # 2) Dempster without discounting = precision-weighted mean for Gaussians (fine grid check)
    G2 = rng.normal(size=(n, K)); V2 = rng.uniform(1, 5, (n, K))
    s2 = predictive_sd(V2, A, B) ** 2
    pw = (G2 / s2).sum(1) / (1 / s2).sum(1)
    c, P = bayes_masses(G2, V2, A, B, nb=4096)
    assert np.allclose(dempster(c, P), pw, atol=0.01), (dempster(c, P), pw)
    # 2b) far-apart sources: Dempster still equals the precision-weighted mean (no floor)
    G2[:, 0] += 40.0
    s2 = predictive_sd(V2, A, B) ** 2
    pw = (G2 / s2).sum(1) / (1 / s2).sum(1)
    c, P = bayes_masses(G2, V2, A, B, nb=4096)
    assert np.allclose(dempster(c, P), pw, atol=0.05), (dempster(c, P), pw)
    # 3) one wild source with huge evidence: Dempster follows it, agreement discounting ignores it
    G3 = np.zeros((1, K)); G3[0, 0] = 50.0; V3 = np.full((1, K), 2.0); V3[0, 0] = 200.0
    o3, _ = all_bf(G3, V3, A[:1], B[:1], np.ones(K))
    assert o3["DS_dempster"][0] > 10, o3
    assert abs(o3["DS_agree"][0]) < 0.5, o3
    assert abs(o3["DS_deng"][0]) < 0.5 and abs(o3["DS_murphy"][0]) < 0.5, o3
    # 4) r = 0 for all: fallback flagged
    c, P = bayes_masses(G3, V3, A[:1], B[:1])
    _, bad = dempster_discounted(c, P, np.zeros((1, K)))
    assert bad.all()
    print("bf selftest ok", {k: float(v[0]) for k, v in o3.items()})


if __name__ == "__main__":
    _selftest()
