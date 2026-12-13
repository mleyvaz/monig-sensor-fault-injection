"""Typed evidential fusion for multi-source regression (NEL-2).

Each of K sources reports a Normal-Inverse-Gamma posterior NIG(gamma_k, nu_k, alpha_k, beta_k), as in
deep evidential regression (Amini et al., 2020). MoNIG (Ma et al., NeurIPS 2021) fuses them by

    nu = sum nu_k,  gamma = sum nu_k gamma_k / nu,  alpha = sum alpha_k + (K-1)/2,
    beta = sum beta_k + 1/2 sum nu_k (gamma_k - gamma)^2,

so the between-source disagreement enters beta, which feeds both the aleatoric term beta/(alpha-1)
and the epistemic term beta/(nu(alpha-1)).

The typed alternative keeps three quantities apart:
  aleatoric   A = sum beta_k / (sum alpha_k - K)          (within-source noise only)
  epistemic   E_k = beta_k / (nu_k (alpha_k - 1))           (variance of each source's mean)
  conflict    Q = sum w_k (gamma_k - gamma_w)^2,  w_k = 1/(c E_k)   (Cochran's heterogeneity)
and chooses the location by a test on Q: the precision-weighted mean when Q is compatible with
chi2_{K-1} (no conflict), the weighted median otherwise. The factor c calibrates the sources'
epistemic variances on clean validation data (method of moments: E[Q] = K-1 without conflict).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2


def monig_fuse(G, V, A, B):
    """MoNIG fusion of arrays of shape (n, K). Returns location, aleatoric, epistemic."""
    K = G.shape[1]
    v = V.sum(1)
    g = (V * G).sum(1) / v
    a = A.sum(1) + (K - 1) / 2
    b = B.sum(1) + 0.5 * (V * (G - g[:, None]) ** 2).sum(1)
    return {"loc": g, "ale": b / (a - 1), "epi": b / (v * (a - 1)), "nu": v, "alpha": a, "beta": b}


def weighted_median(G, W):
    """Row-wise weighted median of G with non-negative weights W (arrays (n, K))."""
    idx = np.argsort(G, axis=1)
    Gs = np.take_along_axis(G, idx, 1)
    Ws = np.take_along_axis(W, idx, 1)
    cw = np.cumsum(Ws, 1)
    half = cw[:, -1:] / 2
    j = (cw < half).sum(1)
    return Gs[np.arange(len(G)), j]


def heterogeneity(G, Evar, c=1.0):
    """Cochran's Q with precision weights 1/(c*Evar); returns Q, weighted mean, weights, tau2 (DL)."""
    w = 1.0 / (c * Evar)
    gw = (w * G).sum(1) / w.sum(1)
    Q = (w * (G - gw[:, None]) ** 2).sum(1)
    K = G.shape[1]
    denom = w.sum(1) - (w ** 2).sum(1) / w.sum(1)
    tau2 = np.maximum(0.0, (Q - (K - 1)) / denom)
    return Q, gw, w, tau2


def calibrate_c(G, Evar):
    """Scale c such that the mean of Q on clean data equals K-1 (method of moments)."""
    K = G.shape[1]
    Q1, *_ = heterogeneity(G, Evar, 1.0)
    return max(float(np.mean(Q1)) / (K - 1), 1e-12)


def consensus_fuse(G, V, A, B, c=1.0, level=0.99):
    """Typed consensus fusion (TCF), proposed after experiment 16: the location ignores the sources'
    own confidence (unweighted median of the source means); the report keeps the three types apart:
    aleatoric = median over sources of beta_k/(alpha_k-1) (robust to a minority of faulty sources),
    epistemic = (pi/2) * median over sources of E_k / K, conflict = Cochran's Q (scale c) and its flag."""
    K = G.shape[1]
    Evar = B / (V * (A - 1))
    Q, *_ = heterogeneity(G, Evar, c)
    return {"loc": np.median(G, 1), "ale": np.median(B / (A - 1), 1),
            "epi": (np.pi / 2) * np.median(Evar, 1) / K, "Q": Q, "flag": Q > chi2.ppf(level, K - 1)}


def typed_fuse(G, V, A, B, c=1.0, level=0.99):
    """Typed fusion. Returns location, aleatoric (within-source only), epistemic of the location,
    conflict statistic Q, DerSimonian-Laird tau2, and the conflict flag."""
    K = G.shape[1]
    Evar = B / (V * (A - 1))
    Q, gw, w, tau2 = heterogeneity(G, Evar, c)
    flag = Q > chi2.ppf(level, K - 1)
    gm = weighted_median(G, w)
    loc = np.where(flag, gm, gw)
    ale = B.sum(1) / (A.sum(1) - K)
    epi_mean = 1.0 / w.sum(1)
    # variance of a weighted median ~ (pi/2) x variance of the weighted mean (normal efficiency)
    epi = np.where(flag, (np.pi / 2) * epi_mean, epi_mean)
    return {"loc": loc, "ale": ale, "epi": epi, "Q": Q, "tau2": tau2, "flag": flag,
            "loc_mean": gw, "loc_median": gm}
