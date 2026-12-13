"""Exp. 46: numerical re-check of Propositions 1-3 and Corollary 1 of the paper (v9), with the repaired domain of
Proposition 3 (source shapes alpha_k^0 > 1).   python check_theory.py  ->  results/theory_check.json"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from nel.typed_fusion import monig_fuse  # noqa: E402

rng = np.random.default_rng(4601)
N = 20000
out = {"n_configurations": N}

# ---------------- Proposition 1: S_lambda fuses to the same NIG; disagreement lambda^2 D; sources noisier
worst = {"fused": 0.0, "D": 0.0}
mono = True
for K in (2, 3, 5, 14):
    n = N // 4
    G = rng.normal(0, 3, (n, K))
    V = np.exp(rng.normal(0, 2, (n, K)))
    A = 1 + np.exp(rng.normal(0, 1, (n, K)))
    B = np.exp(rng.normal(0, 2, (n, K)))
    lam = rng.uniform(0, 1, (n, 1))
    M = monig_fuse(G, V, A, B)
    g = M["loc"][:, None]
    Gl = g + lam * (G - g)
    Bl = B + 0.5 * (1 - lam ** 2) * V * (G - g) ** 2
    Ml = monig_fuse(Gl, V, A, Bl)
    for k in ("loc", "nu", "alpha", "beta", "ale", "epi"):
        worst["fused"] = max(worst["fused"], float(np.max(np.abs(Ml[k] - M[k]) / (np.abs(M[k]) + 1e-12))))
    D = 0.5 * (V * (G - g) ** 2).sum(1)
    Dl = 0.5 * (V * (Gl - Ml["loc"][:, None]) ** 2).sum(1)
    worst["D"] = max(worst["D"], float(np.max(np.abs(Dl - lam[:, 0] ** 2 * D) / (D + 1e-12))))
    mono &= bool(np.all(Bl / (A - 1) >= B / (A - 1)) and np.all(Bl / (V * (A - 1)) >= B / (V * (A - 1))))
out["prop1_max_rel_diff_fused"] = worst["fused"]
out["prop1_max_rel_diff_disagreement"] = worst["D"]
out["prop1_sources_at_least_as_uncertain"] = mono

# ---------------- Corollary 1 on a concrete P1: a statistic of the fused NIG has the same distribution under P0 and P1
K, n = 5, 5000
G = rng.normal(0, 1, (n, K)); G[:, :2] += 2.0  # two of five sources shifted: P1
V = np.exp(rng.normal(1, 0.5, (n, K))); A = 1 + np.exp(rng.normal(0, 0.5, (n, K))); B = np.exp(rng.normal(0, 0.5, (n, K)))
M1 = monig_fuse(G, V, A, B)
g = M1["loc"][:, None]
lam = 0.3
M0 = monig_fuse(g + lam * (G - g), V, A, B + 0.5 * (1 - lam ** 2) * V * (G - g) ** 2)
thr = np.quantile(M0["ale"], 0.95)
out["cor1_size_under_P0"] = float((M0["ale"] > thr).mean())
out["cor1_power_under_P1"] = float((M1["ale"] > thr).mean())
D1 = 0.5 * (V * (G - g) ** 2).sum(1)
dthr = np.quantile(lam ** 2 * D1, 0.95)
out["cor1_prefusion_D_size"] = float((lam ** 2 * D1 > dthr).mean())
out["cor1_prefusion_D_power"] = float((D1 > dthr).mean())

# ---------------- Proposition 2: conjugate sources with persistent conflict
K, sigma2 = 3, 1.0
mu = np.array([0.0, 0.0, 2.0])
pi = np.array([1 / 3, 1 / 3, 1 / 3])
lim_ale = sigma2 + float((pi * (mu - (pi * mu).sum()) ** 2).sum())
rows = []
for n in (30, 300, 3000, 30000, 300000):
    nk = (pi * n).astype(int)
    G_, V_, A_, B_ = [], [], [], []
    for k in range(K):
        x = rng.normal(mu[k], np.sqrt(sigma2), nk[k])
        nu0, a0, b0, g0 = 1.0, 2.0, 1.0, 0.0
        xb = x.mean()
        G_.append((nu0 * g0 + nk[k] * xb) / (nu0 + nk[k])); V_.append(nu0 + nk[k]); A_.append(a0 + nk[k] / 2)
        B_.append(b0 + 0.5 * ((x - xb) ** 2).sum() + 0.5 * nk[k] * nu0 / (nu0 + nk[k]) * (xb - g0) ** 2)
    M = monig_fuse(np.array([G_]), np.array([V_], float), np.array([A_]), np.array([B_]))
    rows.append({"n": n, "loc": float(M["loc"][0]), "ale": float(M["ale"][0]), "epi": float(M["epi"][0])})
out["prop2"] = {"limit_loc": float((pi * mu).sum()), "limit_ale": lim_ale, "limit_epi": 0.0, "path": rows}

# ---------------- Proposition 3 (repaired domain alpha_k^0 > 1): closed forms and exclusion threshold
worst3, excl_ok, src_ok = 0.0, True, True
for K in (2, 3, 5, 14):
    n = N // 4
    G = rng.normal(0, 3, (n, K)); V0 = np.exp(rng.normal(0, 1, (n, K)))
    A0 = 1 + np.exp(rng.normal(0, 1, (n, K))); B0 = np.exp(rng.normal(0, 1, (n, K)))
    t = np.exp(rng.uniform(0, np.log(1e4), (n, 1)))  # t >= 1
    M = monig_fuse(G, t * V0, t * A0, t * B0)
    g = (V0 * G).sum(1) / V0.sum(1)
    V_, A_, B_ = V0.sum(1), A0.sum(1), B0.sum(1)
    D0 = 0.5 * (V0 * (G - g[:, None]) ** 2).sum(1)
    den = t[:, 0] * A_ + (K - 3) / 2
    ale, epi = t[:, 0] * (B_ + D0) / den, (B_ + D0) / (V_ * den)
    worst3 = max(worst3, float(np.max(np.abs(M["loc"] - g) / (np.abs(g) + 1e-9))), float(np.max(np.abs(M["ale"] - ale) / ale)),
                 float(np.max(np.abs(M["epi"] - epi) / epi)))
    src_ok &= bool(np.all(t * A0 > 1) and np.all(den > 0))
    z, mustar = 1.96, g + rng.choice([-1, 1], n) * rng.uniform(0.1, 2, n)
    need = z ** 2 * (B_ + D0) / (V_ * (g - mustar) ** 2)
    excluded = np.abs(g - mustar) > z * np.sqrt(M["epi"])
    excl_ok &= bool(np.all(excluded == (den > need)))
out["prop3_max_rel_diff_closed_form"] = worst3
out["prop3_source_and_fused_variances_exist_for_all_t_ge_1"] = src_ok
out["prop3_exclusion_condition_matches"] = excl_ok
# the v8 statement allowed 0 < alpha_k^0 <= 1: there the source variances do not exist at t = 1
A_bad = rng.uniform(0.05, 1.0, (1000, 5))
out["prop3_v8_domain_sources_without_finite_variance_at_t1"] = float(np.mean(A_bad - 1 <= 0))
(HERE / "results").mkdir(exist_ok=True)
(HERE / "results/theory_check.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
