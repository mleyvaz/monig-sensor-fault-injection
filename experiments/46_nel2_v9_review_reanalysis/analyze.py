"""Exp. 46 analysis (post hoc; definitions fixed in README.md before the reruns). Reads results/rows/*.npz and
results/s8_flags.npz, writes results/summary.json.   python analyze.py"""
import json
from pathlib import Path

import numpy as np

from common import claude_progress

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ROWS = HERE / "results/rows"
NB = 2000
METRICS = ("rmse", "medae", "q95", "trim")
PAIRS_S8 = [("gate_median", "MoNIG"), ("gate_median", "median"), ("gate_median", "gate_MoNIG"), ("gate_median", "huber"),
            ("gate_median", "MoNIG_full"), ("gate_median", "brooks_iyengar"), ("median", "MoNIG"), ("median", "MoNIG_full")]
PAIRS_INTEL = PAIRS_S8 + [("TCF", "gate_median")]
ALTS20 = ["MoNIG", "mean", "trimmed_mean", "huber", "DL_random_effects", "gate_MoNIG", "MoNIG_e2e", "gauss_IVW",
          "gate_median", "gauss_mean", "gauss_median"]  # every rule of experiment 20 except TCF


def met(a):
    """a: absolute errors. RMSE, median, 95th percentile, RMSE without the 1% largest squared errors (>= 1 row)."""
    if len(a) == 0:
        return dict.fromkeys(METRICS, float("nan"))
    s = np.sort(a)
    drop = max(1, int(np.floor(0.01 * len(s))))
    return {"rmse": float(np.sqrt(np.mean(s ** 2))), "medae": float(np.median(s)), "q95": float(np.quantile(s, 0.95)),
            "trim": float(np.sqrt(np.mean(s[:-drop] ** 2))) if len(s) > drop else float("nan")}


def cluster_boot(E, cl, pairs, rng, nb=NB):
    """E: rule -> absolute errors on the analysed rows; cl: cluster label per row. Percentile intervals of the paired
    differences of every metric, resampling whole clusters."""
    ids = np.unique(cl)
    where = [np.where(cl == c)[0] for c in ids]
    rules = sorted({r for p in pairs for r in p})
    point = {r: met(E[r]) for r in rules}
    draws = {p: {m: [] for m in METRICS} for p in pairs}
    for _ in range(nb):
        idx = np.concatenate([where[j] for j in rng.integers(0, len(ids), len(ids))])
        mm = {r: met(E[r][idx]) for r in rules}
        for a, b in pairs:
            for m in METRICS:
                draws[(a, b)][m].append(mm[a][m] - mm[b][m])
    out = {}
    for a, b in pairs:
        out[f"{a}-{b}"] = {m: {"diff": point[a][m] - point[b][m],
                               "lo": float(np.nanpercentile(draws[(a, b)][m], 2.5)),
                               "hi": float(np.nanpercentile(draws[(a, b)][m], 97.5))} for m in METRICS}
    return out, len(ids)


def episodes(t, mask, gap=10):
    """Episode label for rows in mask: maximal runs of masked rows at most `gap` minutes apart; -1 elsewhere."""
    lab = -np.ones(len(t), int)
    idx = np.where(mask)[0]
    if len(idx):
        brk = np.r_[True, np.diff(t[idx]) > gap]
        lab[idx] = np.cumsum(brk) - 1
    return lab


def verdict(ci):
    return "lt" if ci["hi"] < 0 else "gt" if ci["lo"] > 0 else "tie"


# =============================================================== Study 8 (SensEURCity)
def s8():
    FL = np.load(HERE / "results/s8_flags.npz", allow_pickle=True)
    C42 = ROOT / "experiments/42_nel2_senseurcity/cache"
    out, stack = {}, {}
    files = sorted(ROWS.glob("s8_D*_seed*.npz"))
    for j, p in enumerate(files):
        claude_progress("-n", "exp46-analyze", f"S8 {j}/{len(files)}")
        d = np.load(p, allow_pickle=True)
        run = p.stem[3:]
        direction, seed = run.split("_seed")
        units = [str(u) for u in d["units"]]
        t, y, F, G, V, keep = d["t"], d["y"], d["F"], d["G"], d["V"], d["keep"]
        K = len(units)
        rng = np.random.default_rng(46100 + int(seed) + (0 if direction == "D1" else 100))
        nf = F.sum(1)
        fr, clean = (nf >= 1) & (nf <= 6), nf == 0
        preds = {k[5:]: d[k] for k in d.files if k.startswith("pred_")}
        E = {m: np.abs(v - y) for m, v in preds.items()}
        ep = episodes(t, fr)
        day = t // 1440
        R = {"n_test": int(len(t)), "n_fault_rows": int(fr.sum()), "n_episodes": int(ep.max() + 1),
             "n_fault_days": int(len(np.unique(day[fr]))), "reproduction_diff": float(d["reproduction_diff"]),
             "n_joint_train": int(d["n_joint_train"]), "full_val_l1": float(d["full_val_l1"]),
             "metrics_fault": {m: met(e[fr]) for m, e in E.items()}, "metrics_clean": {m: met(e[clean]) for m, e in E.items()}}
        ep_sizes = np.bincount(ep[fr])
        R["episode_rows_max_share"] = float(ep_sizes.max() / fr.sum())
        R["pairs_episode"], _ = cluster_boot({m: e[fr] for m, e in E.items()}, ep[fr], PAIRS_S8, rng)
        R["pairs_day"], _ = cluster_boot({m: e[fr] for m, e in E.items()}, day[fr], PAIRS_S8[:3], rng, 1000)
        # ---- flag types of the flagged (row, source) pairs of the test rows
        cat = {}
        for c in ("outlier", "values", "trh", "inv"):
            M = np.zeros(F.shape, bool)
            for k, u in enumerate(units):
                tt = np.load(C42 / f"{u}.npz")["t"]
                ii = np.searchsorted(tt, t)
                assert np.array_equal(tt[ii], t)
                M[:, k] = FL[f"{u}_{c}"][ii]
            cat[c] = M
        assert np.array_equal(cat["outlier"] | cat["values"] | cat["trh"] | cat["inv"], F)
        R["flag_pairs"] = {c: int((M & fr[:, None]).sum()) for c, M in cat.items()}
        R["flag_pairs"]["total"] = int((F & fr[:, None]).sum())
        R["flag_pairs_by_unit"] = {u: int((F[:, k] & fr).sum()) for k, u in enumerate(units) if (F[:, k] & fr).any()}
        sig = ((cat["outlier"] | cat["values"]) & F).any(1)
        gate_hit = (~keep & F).any(1)
        subsets = {"signal_flag": fr & sig, "limit_flag_only": fr & ~sig, "gate_fired": fr & gate_hit, "gate_silent": fr & ~gate_hit}
        R["subsets"] = {}
        for nm, msk in subsets.items():
            S = {"n_rows": int(msk.sum()), "n_episodes": int(len(np.unique(ep[msk]))) if msk.any() else 0,
                 "metrics": {m: met(e[msk]) for m, e in E.items()}}
            if msk.sum() >= 20 and S["n_episodes"] >= 5:
                S["pairs_episode"], _ = cluster_boot({m: e[msk] for m, e in E.items()}, ep[msk], PAIRS_S8, rng, 1000)
            R["subsets"][nm] = S
        R["gate_equals_median_rows"] = float(np.mean(preds["gate_median"][fr] == preds["median"][fr]))
        # ---- unit-matched evidence
        R["evidence"] = evidence_s8(t, F, V, fr, clean, ep, units, rng)
        out[run] = R
        st = stack.setdefault(direction, {"E": {m: [] for m in E}, "ep": []})
        for m, e in E.items():
            st["E"][m].append(e[fr])
        st["ep"].append(ep[fr])
    for direction, st in stack.items():
        rng = np.random.default_rng(46150 + (0 if direction == "D1" else 100))
        Es = {m: np.concatenate(v) for m, v in st["E"].items()}
        cl = np.concatenate(st["ep"])  # the three seeds share the episodes: a resampled episode brings its rows in all seeds
        pe, n = cluster_boot(Es, cl, PAIRS_S8, rng)
        out[f"{direction}_pooled"] = {"pairs_episode": pe, "n_episodes": n, "metrics_fault": {m: met(e) for m, e in Es.items()}}
    return out


def evidence_s8(t, F, V, fr, clean, ep, units, rng):
    K = len(units)
    lv = np.log(V)
    pooled = float(np.median(V[fr][F[fr]]) / np.median(V[fr][~F[fr]]))
    ci = np.where(clean)[0]
    tc = t[ci]
    clean_med = np.median(V[clean], 0)
    res = {"pooled_cross_unit_ratio": pooled, "clean_nu_spread_max_over_min": float(clean_med.max() / clean_med.min())}
    for win, tag in ((60, "w60"), (1440, "w1440")):
        lr, uu, ee = [], [], []
        unmatched = 0
        for k in range(K):
            for i in np.where(fr & F[:, k])[0]:
                a, b = np.searchsorted(tc, t[i] - win), np.searchsorted(tc, t[i] + win, side="right")
                if b <= a:
                    unmatched += 1
                    continue
                lr.append(lv[i, k] - np.median(lv[ci[a:b], k]))
                uu.append(k)
                ee.append(ep[i])
        lr, uu, ee = np.array(lr), np.array(uu), np.array(ee)
        per = []
        for k in range(K):
            m = uu == k
            if m.sum() >= 5:
                per.append({"unit": units[k], "n": int(m.sum()), "median_ratio": float(np.exp(np.median(lr[m]))),
                            "share_above_one": float((lr[m] > 0).mean())})
        boots = []
        ids = np.unique(ee)
        where = [np.where(ee == c)[0] for c in ids]
        for _ in range(NB):
            idx = np.concatenate([where[j] for j in rng.integers(0, len(ids), len(ids))])
            boots.append(np.median(lr[idx]))
        res[tag] = {"n_matched": int(len(lr)), "n_unmatched": int(unmatched), "per_unit": per,
                    "units_above_one": int(sum(u["median_ratio"] > 1 for u in per)),
                    "units_below_one": int(sum(u["median_ratio"] < 1 for u in per)),
                    "within_unit_median_ratio": float(np.exp(np.median(lr))),
                    "ci": [float(np.exp(np.percentile(boots, 2.5))), float(np.exp(np.percentile(boots, 97.5)))],
                    "share_pairs_above_one": float((lr > 0).mean()),
                    "share_pairs_above_10x": float((lr > np.log(10)).mean()),
                    "share_pairs_below_tenth": float((lr < -np.log(10)).mean())}
    return res


# =============================================================== Intel
def intel():
    out, stack = {}, {}
    files = sorted(ROWS.glob("intel_*_seed*.npz"))
    E43 = ROOT / "experiments/43_intel_direct_comparisons/results"
    for j, p in enumerate(files):
        claude_progress("-n", "exp46-analyze", f"Intel {j}/{len(files)}")
        d = np.load(p, allow_pickle=True)
        _, target, o, s = p.stem.split("_")
        o, seed = int(o[1]), int(s[4:])
        y, day, faulty, V = d["y"], d["day"], d["faulty"], d["V"]
        fa, clean, inr = d["reg_fault"], d["reg_clean"], d["reg_inrange_fault"]
        rng = np.random.default_rng(46200 + 100 * int(target) + 10 * o + seed)
        preds = {k[5:]: d[k] for k in d.files if k.startswith("pred_")}
        E = {m: np.abs(v - y) for m, v in preds.items()}
        R = {"n_fault_rows": int(fa.sum()), "n_fault_days": int(len(np.unique(day[fa]))),
             "n_inrange_rows": int(inr.sum()), "n_inrange_days": int(len(np.unique(day[inr]))),
             "full_val_l1": float(d["full_val_l1"]),
             "metrics_fault": {m: met(e[fa]) for m, e in E.items()}, "metrics_clean": {m: met(e[clean]) for m, e in E.items()},
             "metrics_inrange": {m: met(e[inr]) for m, e in E.items()}}
        R["pairs_day"], _ = cluster_boot({m: e[fa] for m, e in E.items()}, day[fa], PAIRS_INTEL, rng, 1000)
        if inr.sum() >= 10 and R["n_inrange_days"] >= 2:
            R["pairs_day_inrange"], _ = cluster_boot({m: e[inr] for m, e in E.items()}, day[inr], PAIRS_INTEL, rng, 1000)
        # ---- selection-aware interval for TCF minus the best alternative (selection repeated in every draw)
        days = np.unique(day[fa])
        where = [np.where(fa & (day == dd))[0] for dd in days]
        rm = lambda e, idx: float(np.sqrt(np.mean(e[idx] ** 2)))  # noqa: E731
        allf = np.where(fa)[0]
        best = min(ALTS20, key=lambda n: rm(E[n], allf))
        nested, naive = [], []
        for _ in range(NB):
            idx = np.concatenate([where[k] for k in rng.integers(0, len(days), len(days))])
            tcf = rm(E["TCF"], idx)
            nested.append(tcf - min(rm(E[n], idx) for n in ALTS20))
            naive.append(tcf - rm(E[best], idx))
        rec = json.loads((E43 / f"intel_{target}_o{o}.json").read_text())["per_seed"][seed]["boot_TCF_minus_best"]
        R["tcf_minus_best"] = {"best_on_all_rows": best, "point": rm(E["TCF"], allf) - rm(E[best], allf),
                               "nested_ci": [float(np.percentile(nested, 2.5)), float(np.percentile(nested, 97.5))],
                               "naive_ci_recomputed": [float(np.percentile(naive, 2.5)), float(np.percentile(naive, 97.5))],
                               "recorded_best": rec["best"], "recorded_naive_ci": rec["ci"]}
        # ---- unit-matched evidence: same source, clean test rows with target within 1 degree C
        ci_ = np.where(clean)[0]
        order = ci_[np.argsort(y[ci_])]
        ys = y[order]
        lv = np.log(V)
        src = json.loads((E43 / f"intel_{target}_o{o}.json").read_text())["sources"]
        per = []
        for k in range(V.shape[1]):
            rows = np.where(fa & faulty[:, k])[0]
            lr, fallback = [], 0
            for i in rows:
                a, b = np.searchsorted(ys, y[i] - 1.0), np.searchsorted(ys, y[i] + 1.0, side="right")
                if b <= a:
                    fallback += 1
                    continue
                lr.append(lv[i, k] - np.median(lv[order[a:b], k]))
            if len(rows) >= 5 and len(ci_):
                all_ratio = float(np.exp(np.median(lv[rows, k]) - np.median(lv[ci_, k])))
                per.append({"mote": int(src[k]), "n_fault_rows": int(len(rows)), "n_matched": int(len(lr)),
                            "n_no_target_match": int(fallback),
                            "ratio_target_matched": float(np.exp(np.median(lr))) if len(lr) >= 5 else None,
                            "ratio_all_clean_rows": all_ratio})
        R["evidence"] = {"pooled_cross_unit_ratio": float(np.median(V[fa][faulty[fa]]) / np.median(V[fa][~faulty[fa]])),
                         "clean_nu_spread_max_over_min": float(np.median(V[clean], 0).max() / np.median(V[clean], 0).min()) if clean.any() else None,
                         "per_source": per}
        out[p.stem[6:]] = R
        st = stack.setdefault(o, {"E": {m: [] for m in E}, "day": [], "Ein": {m: [] for m in E}, "dayin": []})
        for m, e in E.items():
            st["E"][m].append(e[fa])
            st["Ein"][m].append(e[inr])
        st["day"].append(day[fa])
        st["dayin"].append(day[inr])
    for o, st in stack.items():
        claude_progress("-n", "exp46-analyze", f"Intel building-level origin {o}")
        rng = np.random.default_rng(46300 + o)
        Es = {m: np.concatenate(v) for m, v in st["E"].items()}
        pe, n = cluster_boot(Es, np.concatenate(st["day"]), PAIRS_INTEL, rng)
        B = {"pairs_day": pe, "n_days": n, "n_rows": int(len(Es["TCF"])), "metrics_fault": {m: met(e) for m, e in Es.items()}}
        Ei = {m: np.concatenate(v) for m, v in st["Ein"].items()}
        pe, n = cluster_boot(Ei, np.concatenate(st["dayin"]), PAIRS_INTEL, rng)
        B.update(pairs_day_inrange=pe, n_days_inrange=n, n_rows_inrange=int(len(Ei["TCF"])), metrics_inrange={m: met(e) for m, e in Ei.items()})
        out[f"building_o{o}"] = B
    return out


if __name__ == "__main__":
    S = {"s8": s8(), "intel": intel(),
         "intel_reproduction": {"max_abs_diff_vs_exp43": max(json.loads(p.read_text())["max_abs_diff_vs_exp43"] for p in (HERE / "results").glob("intel_reproduction*.json")),
                                "runs": sum(json.loads(p.read_text())["runs"] for p in (HERE / "results").glob("intel_reproduction*.json"))},
         "theory": json.loads((HERE / "results/theory_check.json").read_text())}
    (HERE / "results/summary.json").write_text(json.dumps(S, indent=1))
    claude_progress("-n", "exp46-analyze", "done")
    print("written results/summary.json")
