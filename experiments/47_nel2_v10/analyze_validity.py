"""Exp. 47, Task 1 (validity without fault labels) and Task 3 on observed rows (RELIABLE-BA on operational and
reference-invalid rows). Definitions in README.md (committed before this script).
Reads exp. 46 rows + results/intelextra + results/s8extra; writes results/validity.json.   python analyze_validity.py"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from common47 import E46, claude_progress, cluster_boot, episodes, met

HERE = Path(__file__).resolve().parent
ROWS = E46 / "results/rows"
PAIRS = [("gate_median", "MoNIG"), ("gate_median", "median"), ("gate_median", "MoNIG_full"), ("gate_median", "brooks_iyengar"),
         ("median", "MoNIG"), ("gate_median", "RBA_clean"), ("gate_median", "RBA_all"), ("RBA_all", "MoNIG"),
         ("RBA_clean", "MoNIG"), ("gate_median", "RBA_trainrows"), ("RBA_trainrows", "MoNIG")]
NB_RHO, NB = 1000, 2000


def load(kind, stem):
    d = np.load(ROWS / f"{stem}.npz", allow_pickle=True)
    x = np.load(HERE / f"results/{kind}extra/{stem}.npz", allow_pickle=True)
    if kind == "s8":
        day, flag = d["t"] // 1440, d["F"]
        nmax = 6
    else:
        day, flag = d["day"], d["faulty"]
        nmax = 2
    preds = {k[5:]: d[k] for k in d.files if k.startswith("pred_")}
    preds["RBA_clean"], preds["RBA_all"] = x["rba_clean_pred"], x["rba_all_pred"]
    tr = HERE / f"results/{kind}extra/rbatr_{stem}.npz"
    if tr.exists():
        preds["RBA_trainrows"] = np.load(tr)["pred"]
    return dict(y=d["y"], day=day, flag=flag, G=d["G"], V=d["V"], A=d["A"], keep=d["keep"], preds=preds, q99=x["q99"],
                q999=x["q999"], nmax=nmax, t=d["t"] if kind == "s8" else None, rep=json.loads(str(x["rep"])),
                r_clean=x["rba_clean_r"], r_all=x["rba_all_r"])


def spearman_cols(M):
    """Column-wise Spearman of M[:, 2j] with M[:, 2j+1]."""
    R = rankdata(M, axis=0)
    a, b = R[:, 0::2], R[:, 1::2]
    a, b = a - a.mean(0), b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))


def association(D, rng):
    """Within-source Spearman between evidence forms and the source's own absolute error, day-bootstrap intervals."""
    y, G, V, A, day = D["y"], D["G"], D["V"], D["A"], D["day"]
    err = np.abs(G - y[:, None])
    K = G.shape[1]
    forms = {"nu": V, "total_evidence": 2 * V + A, "weight_share": V / V.sum(1, keepdims=True)}
    cols = []
    for f in forms.values():
        for k in range(K):
            cols += [f[:, k], err[:, k]]
    M = np.column_stack(cols)
    point = spearman_cols(M)
    ids = np.unique(day)
    where = [np.where(day == c)[0] for c in ids]
    draws = np.array([spearman_cols(M[np.concatenate([where[j] for j in rng.integers(0, len(ids), len(ids))])])
                      for _ in range(NB_RHO)])
    lo, hi = np.percentile(draws, 2.5, 0), np.percentile(draws, 97.5, 0)
    out = {}
    for i, f in enumerate(forms):
        s = slice(i * K, (i + 1) * K)
        out[f] = {"rho": point[s].tolist(), "lo": lo[s].tolist(), "hi": hi[s].tolist()}
    return out


def discrimination(D, inv, rng):
    V, day = D["V"], D["day"]
    K = V.shape[1]
    per = []
    for k in range(K):
        a, b = inv[:, k], ~inv[:, k]
        if a.sum() >= 20 and b.sum() >= 20:
            per.append({"source": k, "n_invalid": int(a.sum()), "auroc_nu_valid": float(roc_auc_score(b, V[:, k])),
                        "ratio_nu_invalid_over_valid": float(np.median(V[a, k]) / np.median(V[b, k]))})
    res = {"per_source": per}
    if per:
        ks = [p["source"] for p in per]
        ids = np.unique(day)
        where = [np.where(day == c)[0] for c in ids]
        bs = []
        for _ in range(500):
            idx = np.concatenate([where[j] for j in rng.integers(0, len(ids), len(ids))])
            v = [roc_auc_score(~inv[idx, k], V[idx, k]) for k in ks if 0 < inv[idx, k].sum() < len(idx)]
            bs.append(np.mean(v))
        res["mean_auroc"] = float(np.mean([p["auroc_nu_valid"] for p in per]))
        res["mean_auroc_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    # within-row: worst invalid source vs the valid sources (raw nu, and nu standardised by the source's test median)
    err = np.abs(D["G"] - D["y"][:, None])
    rows = inv.any(1) & (~inv).any(1)
    Vs = V / np.median(V, 0, keepdims=True)
    w = []
    for Z, nm in ((V, "raw"), (Vs, "standardised")):
        e = np.where(inv, err, -np.inf)[rows]
        worst = e.argmax(1)
        zw = Z[rows][np.arange(rows.sum()), worst]
        zv = np.nanmedian(np.where(~inv[rows], Z[rows], np.nan), 1)
        res[f"within_row_{nm}_share_invalid_more_nu"] = float(np.mean(zw > zv)) if rows.any() else None
        w.append(nm)
    res["within_row_n"] = int(rows.sum())
    return res


def agreement(flag, inv, keep):
    def tab(a, b):
        tp, fp, fn, tn = (a & b).sum(), (a & ~b).sum(), (~a & b).sum(), (~a & ~b).sum()
        n = tp + fp + fn + tn
        po = (tp + tn) / n
        pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
        return {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
                "share_of_reference_invalid_flagged": float(tp / (tp + fn)) if tp + fn else None,
                "share_of_flagged_reference_invalid": float(tp / (tp + fp)) if tp + fp else None,
                "kappa": float((po - pe) / (1 - pe)) if pe < 1 else None}
    return {"pairs_flag": tab(flag, inv), "pairs_gate": tab(~keep, inv), "rows_flag": tab(flag.any(1), inv.any(1))}


def finite_rows(preds):
    """Amendment 6: rows on which every rule's prediction is finite."""
    return np.all(np.column_stack([np.isfinite(p) for p in preds.values()]), 1)


def compare(D, mask, cl, rng, nb=NB):
    fin = finite_rows(D["preds"])
    n_drop = int((mask & ~fin).sum())
    mask = mask & fin
    E = {m: np.abs(p - D["y"])[mask] for m, p in D["preds"].items()}
    if mask.sum() < 20 or len(np.unique(cl[mask])) < 5:
        return {"n_rows": int(mask.sum()), "n_nonfinite_dropped": n_drop, "metrics": {m: met(e) for m, e in E.items()}}
    pe, n = cluster_boot(E, cl[mask], [p for p in PAIRS if p[0] in E and p[1] in E], rng, nb)
    return {"n_rows": int(mask.sum()), "n_nonfinite_dropped": n_drop, "n_clusters": n,
            "metrics": {m: met(e) for m, e in E.items()}, "pairs": pe}


def one(kind, stem, seedbase):
    D = load(kind, stem)
    rng = np.random.default_rng(seedbase)
    err = np.abs(D["G"] - D["y"][:, None])
    R = {"reproduction": D["rep"]}
    R["association"] = association(D, rng)
    stack = {}
    for lev in ("q99", "q999"):
        inv = err > D[lev][None, :]
        ninv, nflag = inv.sum(1), D["flag"].sum(1)
        minority = (ninv >= 1) & (ninv <= D["nmax"])
        op = (nflag >= 1) & (nflag <= D["nmax"])
        S = {"share_pairs_invalid": float(inv.mean()), "share_pairs_invalid_flagged": float(inv[D["flag"]].mean()) if D["flag"].any() else None,
             "share_pairs_invalid_unflagged": float(inv[~D["flag"]].mean()),
             "n_rows_minority": int(minority.sum()), "n_rows_majority": int((ninv > D["nmax"]).sum()),
             "agreement": agreement(D["flag"], inv, D["keep"])}
        if lev == "q99":
            S["discrimination"] = discrimination(D, inv, rng)
            if kind == "s8":
                cl = episodes(D["t"], minority)
                S["compare_minority_episode"] = compare(D, minority, cl, rng)
            S["compare_minority_day"] = compare(D, minority, D["day"], rng, 1000)
            S["compare_minority_unflagged_day"] = compare(D, minority & (nflag == 0), D["day"], rng, 1000)
            S["compare_minority_flagged_day"] = compare(D, minority & (nflag >= 1), D["day"], rng, 1000)
            S["compare_any_invalid_day"] = compare(D, ninv >= 1, D["day"], rng, 1000)
            # Task 3 on the operational fault rows (exp. 46 regime)
            S["compare_operational_day"] = compare(D, op, D["day"], rng, 1000)
            if kind == "s8":
                S["compare_operational_episode"] = compare(D, op, episodes(D["t"], op), rng)
            # learned reliabilities: flagged vs unflagged sources on operational fault rows
            S["rba_reliability"] = {v: {"flagged": float(np.median(D[f"r_{v}"][op][D["flag"][op]])) if op.any() else None,
                                        "unflagged": float(np.median(D[f"r_{v}"][op][~D["flag"][op]])) if op.any() else None,
                                        "ref_invalid": float(np.median(D[f"r_{v}"][inv])) if inv.any() else None,
                                        "ref_valid": float(np.median(D[f"r_{v}"][~inv]))} for v in ("clean", "all")}
            fin = finite_rows(D["preds"])  # amendment 6
            stack = {"E": {m: np.abs(p - D["y"]) for m, p in D["preds"].items()}, "minority": minority & fin, "op": op & fin,
                     "day": D["day"], "unflagged": nflag == 0,
                     "n_nonfinite_dropped": {"minority": int((minority & ~fin).sum()), "op": int((op & ~fin).sum())}}
        R[lev] = S
    return R, stack


def pooled(stacks, nb=NB, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for nm in ("minority", "op"):
        E = {m: np.concatenate([s["E"][m][s[nm]] for s in stacks]) for m in stacks[0]["E"]}
        cl = np.concatenate([s["day"][s[nm]] for s in stacks])
        pe, n = cluster_boot(E, cl, [p for p in PAIRS if p[0] in E and p[1] in E], rng, nb)
        out[nm] = {"n_rows": int(len(cl)), "n_days": n, "metrics": {m: met(e) for m, e in E.items()}, "pairs": pe,
                   "n_nonfinite_dropped": int(sum(s["n_nonfinite_dropped"][nm] for s in stacks))}
    nm = "minority_unflagged"
    E = {m: np.concatenate([s["E"][m][s["minority"] & s["unflagged"]] for s in stacks]) for m in stacks[0]["E"]}
    cl = np.concatenate([s["day"][s["minority"] & s["unflagged"]] for s in stacks])
    if len(np.unique(cl)) >= 5:
        pe, n = cluster_boot(E, cl, [p for p in PAIRS if p[0] in E and p[1] in E], rng, 1000)
        out[nm] = {"n_rows": int(len(cl)), "n_days": n, "metrics": {m: met(e) for m, e in E.items()}, "pairs": pe}
    return out


if __name__ == "__main__":
    import sys
    kinds = sys.argv[1:] or ["intel", "s8"]
    out = {k: {} for k in kinds}
    groups = {}
    files = (sorted(HERE.glob("results/intelextra/intel_*.npz")) if "intel" in kinds else []) +         (sorted(HERE.glob("results/s8extra/s8_*.npz")) if "s8" in kinds else [])
    for j, p in enumerate(files):
        kind = "s8" if p.stem.startswith("s8") else "intel"
        claude_progress("-n", "exp47-validity", f"{j}/{len(files)} {p.stem}")
        R, st = one(kind, p.stem, 47500 + j)
        out[kind][p.stem] = R
        g = p.stem.split("_seed")[0][3:] if kind == "s8" else "o" + p.stem.split("_o")[1][0]
        groups.setdefault((kind, g), []).append(st)
        print(p.stem, "done", flush=True)
    for (kind, g), sts in groups.items():
        claude_progress("-n", "exp47-validity", f"pooled {kind} {g}")
        out[kind][f"pooled_{g}"] = pooled(sts, seed=47900 + len(g))
    for k in kinds:
        (HERE / f"results/validity_{k}.json").write_text(json.dumps(out[k], indent=1))
    claude_progress("-n", "exp47-validity", "done")
    print("written results/validity_*.json")
