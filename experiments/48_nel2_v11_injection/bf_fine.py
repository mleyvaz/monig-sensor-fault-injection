"""Amendment 5: belief-function rules of bf.py on a corrected frame. Same Gaussian bin masses (log domain, renormalised
on the frame), same rules and read-out; per row the frame is [min G - 8 s_min, max G + 8 s_min] and the bin width is
at most s_min / (4 sqrt(K)) (number of bins = next power of two, >= 256, <= 2^17)."""
import numpy as np
from scipy.special import logsumexp, ndtr

import bf

NB_MIN, NB_MAX = 256, 2 ** 17
CELL_BUDGET = 2 ** 20  # rows x K x bins per chunk (lowered from 2**22 for memory; results unchanged)


def frame(G, s, refine=1):
    smin = s.min(1)
    lo, hi = G.min(1) - 8 * smin, G.max(1) + 8 * smin
    need = (hi - lo) / (smin / (4 * np.sqrt(G.shape[1]))) * refine
    nb = np.clip(2 ** np.ceil(np.log2(np.maximum(need, 1))), NB_MIN, NB_MAX).astype(int)
    return lo, hi, nb, need * 1.0 > NB_MAX


def masses(G, s, lo, hi, nb):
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


def _rules_on(c, logP, rates):
    out = {"dempster": bf.dempster(c, logP), "murphy": bf.murphy(c, logP), "deng": bf.deng(c, logP)}
    for name, r in rates.items():
        v, bad = bf.dempster_discounted(c, logP, r)
        out[name] = (v, bad)
    return out


def rules(G, s, rates, refine=1, with_deng=True):
    """G, s: (n, K). rates: {name: (n, K) discount rates}. Returns {rule: (n,)} and fallback flags, plus frame info."""
    n, K = G.shape
    lo, hi, nb, capped = frame(G, s, refine)
    res = {k: np.empty(n) for k in ("dempster", "murphy", "deng")}
    res.update({k: np.empty(n) for k in rates})
    bad = {k: np.zeros(n, bool) for k in rates}
    for b in np.unique(nb):
        idx = np.where(nb == b)[0]
        step = max(1, CELL_BUDGET // (K * b))
        for j in range(0, len(idx), step):
            ii = idx[j:j + step]
            c, logP = masses(G[ii], s[ii], lo[ii], hi[ii], int(b))
            res["dempster"][ii] = bf.dempster(c, logP)
            res["murphy"][ii] = bf.murphy(c, logP)
            res["deng"][ii] = bf.deng(c, logP) if with_deng else np.nan
            for name, r in rates.items():
                v, bd = bf.dempster_discounted(c, logP, r[ii])
                v[bd] = np.median(G[ii][bd], 1)
                res[name][ii], bad[name][ii] = v, bd
    return res, bad, dict(nb_median=float(np.median(nb)), nb_max=int(nb.max()), n_capped=int(capped.sum()))


RULES = None  # set to bf_fast.rules by fine48.py (execution note of amendment 5); None = numpy rules() below


def all_fine(G, V, A, B, hw, scale, scale_val, refine=1, frames=("self", "fix", "cw")):
    """Every belief-function code of exp. 48 / amendment 4 on the corrected frame. Returns predictions, fallback flags
    and frame info; codes carry the suffix _fine."""
    rv, rt = bf.agree_rates(G, scale_val), bf.agree_rates(G, scale)
    s_self = bf.predictive_sd(V, A, B)
    s_fix = np.broadcast_to(hw[None, :] / 1.96, G.shape).astype(float)
    s_cw = np.full(G.shape, float(np.median(hw)) / 1.96)
    r_stat = np.broadcast_to(np.minimum(1.0, np.median(hw) / hw)[None, :], G.shape).clip(0.0, 1 - 1e-9)
    out, flags, info = {}, {}, {}
    ru = RULES or rules
    if "self" in frames:
        r, b, info["self"] = ru(G, s_self, {"agree": rt, "agree_val": rv}, refine)
        for k in ("dempster", "murphy", "deng", "agree", "agree_val"):
            out[f"DS_{k}_fine"] = r[k]
        flags.update({f"DS_{k}_fine": b[k] for k in b})
    if "fix" in frames:
        r, b, info["fix"] = ru(G, s_fix, {"agree": rt, "agree_val": rv, "stat": r_stat}, refine)
        for k in ("dempster", "murphy", "deng", "agree", "agree_val"):
            out[f"DSfix_{k}_fine"] = r[k]
        out["DSstat_fine"] = r["stat"]
        flags.update({f"DSfix_{k}_fine": b[k] for k in ("agree", "agree_val")})
        flags["DSstat_fine"] = b["stat"]
    if "cw" in frames:
        r, b, info["cw"] = ru(G, s_cw, {"agree_val": rv}, refine, with_deng=False)
        out["DScw_agree_val_fine"] = r["agree_val"]
        flags["DScw_agree_val_fine"] = b["agree_val"]
    out["DS_dempster_exact"] = (G / s_self ** 2).sum(1) / (1 / s_self ** 2).sum(1)
    out["DSfix_dempster_exact"] = (G / s_fix ** 2).sum(1) / (1 / s_fix ** 2).sum(1)
    return out, flags, info


def _selftest():
    rng = np.random.default_rng(1)
    n, K = 50, 5
    G = rng.normal(20, 1, (n, K)); s = rng.uniform(5, 20, (n, K))
    G[:, 4] += 100; s[:, 4] = 52021.0  # the failing case of amendment 5
    pw = (G / s ** 2).sum(1) / (1 / s ** 2).sum(1)
    r, _, info = rules(G, s, {})
    assert np.allclose(r["dempster"], pw, atol=0.02), np.abs(r["dempster"] - pw).max()
    r2, _, _ = rules(G, s, {}, refine=4)
    for k in ("dempster", "murphy", "deng"):
        assert np.allclose(r[k], r2[k], atol=0.02), k
    print("bf_fine selftest ok", info)


if __name__ == "__main__":
    _selftest()
