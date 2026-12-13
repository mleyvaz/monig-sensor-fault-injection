"""Numerical checks of the NEL-2 statements (T1 non-identifiability, T2 asymptotic bias, T3 typed
consistency) and of the typed-fusion code."""
import numpy as np
from scipy.stats import chi2

from nel.typed_fusion import monig_fuse, typed_fuse, weighted_median, calibrate_c, heterogeneity


def conj(n, gam, sig2):
    """Posterior NIG of a source with n observations around gam, noise sig2 (weak prior)."""
    return gam, float(n), n / 2 + 1.0, n * sig2 / 2


def fuse_sources(srcs):
    G, V, A, B = (np.array([[s[i] for s in srcs]]) for i in range(4))
    return G, V, A, B


def test_T1_nonidentifiability():
    """Proposition 1, exactly as stated: S_lambda has gamma_k = gamma + lambda (gamma_k - gamma) and
    beta_k + (1 - lambda^2) nu_k (gamma_k - gamma)^2 / 2; its MoNIG fusion equals that of S and D_lambda = lambda^2 D."""
    n, s2 = 100, 1.0
    gams = np.array([0.0, 0.0, 2.0])
    S = fuse_sources([conj(n, g, s2) for g in gams])
    fs = monig_fuse(*S)
    G, V, A, B = S
    g = fs["loc"][0]
    D = 0.5 * (V * (G - g) ** 2).sum()
    for lam in (0.0, 0.3, 0.7, 1.0):
        Sl = (g + lam * (G - g), V, A, B + 0.5 * (1 - lam ** 2) * V * (G - g) ** 2)
        fl = monig_fuse(*Sl)
        for key in ("nu", "alpha", "beta", "ale", "epi", "loc"):
            assert np.isclose(fl[key][0], fs[key][0])
        Dl = 0.5 * (V * (Sl[0] - fl["loc"][0]) ** 2).sum()
        assert np.isclose(Dl, lam ** 2 * D)
        assert np.all(Sl[3] >= B) and (lam == 1.0 or np.any(Sl[3] > B))


def test_T2_asymptotic_bias():
    s2, d = 1.0, 2.0
    gams = np.array([0.0, 0.0, d])
    target = s2 + np.mean((gams - gams.mean()) ** 2)
    for n in (1e3, 1e5, 1e7):
        f = monig_fuse(*fuse_sources([conj(n, g, s2) for g in gams]))
        assert abs(f["ale"][0] - target) < 5e-3 * target + 3 * target / n
        assert f["epi"][0] < 10 * target / n
        assert np.isclose(f["loc"][0], gams.mean())


def test_T3_typed_consistency():
    s2, d = 1.0, 2.0
    gams = np.array([0.0, 0.0, d])
    for n in (1e3, 1e5):
        t = typed_fuse(*fuse_sources([conj(n, g, s2) for g in gams]))
        assert abs(t["ale"][0] - s2) < 1e-2
        assert t["flag"][0] and t["loc"][0] == 0.0
    t = typed_fuse(*fuse_sources([conj(1e5, 0.0, s2) for _ in range(3)]))
    assert not t["flag"][0] and np.isclose(t["loc"][0], 0.0)


def test_Q_null_distribution():
    # sources that agree up to their own sampling error: Q ~ chi2(K-1)
    rng = np.random.default_rng(0)
    K, n, s2, m = 5, 50, 1.0, 20000
    G = rng.normal(0, np.sqrt(s2 / n), (m, K))
    V = np.full((m, K), float(n)); A = np.full((m, K), n / 2 + 1.0); B = np.full((m, K), n * s2 / 2)
    Evar = B / (V * (A - 1))
    Q, *_ = heterogeneity(G, Evar)
    assert abs(Q.mean() - (K - 1)) < 0.1 * (K - 1)
    assert abs(np.mean(Q > chi2.ppf(0.99, K - 1)) - 0.01) < 0.005
    assert abs(calibrate_c(G, Evar) - 1) < 0.1


def test_weighted_median():
    G = np.array([[0.0, 1.0, 10.0], [5.0, 1.0, 3.0]])
    W = np.array([[1.0, 1.0, 1.0], [1.0, 3.0, 1.0]])
    assert list(weighted_median(G, W)) == [1.0, 1.0]


def test_T4_consensus_ignores_faulty_evidence():
    from nel.typed_fusion import consensus_fuse
    s2 = 1.0
    healthy = [conj(1e4, 0.0, s2) for _ in range(3)]
    # two faulty sources far away and with enormous self-reported evidence
    faulty = [(50.0, 1e9, 1e9, 1e9 * 0.01), (-30.0, 1e9, 1e9, 1e9 * 0.01)]
    G, V, A, B = fuse_sources(healthy + faulty)
    t = consensus_fuse(G, V, A, B)
    assert t["loc"][0] == 0.0 and abs(t["ale"][0] - s2) < 1e-2
    m = monig_fuse(G, V, A, B)
    assert abs(m["loc"][0]) > 5  # MoNIG follows the confident faulty sources
