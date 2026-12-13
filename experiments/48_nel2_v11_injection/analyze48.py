"""Exp. 48: fixed analysis of PREREGISTRO_v11.md, sections 6-7.  python analyze48.py -> results/summary48.json, RESULTS48.md"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
NB, SEED = 2000, 4848
CORE = ["MoNIG", "mean", "median", "huber", "gate_median", "brooks_iyengar", "DS_dempster", "DS_agree", "DS_murphy", "DS_deng",
        "DSfix_dempster", "DSfix_agree", "DSfix_murphy", "DSfix_deng"]  # DSfix_*: amendment 3, exploratory
SEC = ["MoNIG_full", "RBA_clean", "RBA_all", "RBA_trainrows", "MoNIG", "median", "gate_median"]
PAIRS = [("MoNIG", "median"), ("MoNIG", "gate_median"), ("median", "gate_median"), ("DS_agree", "gate_median"),
         ("DS_dempster", "median"), ("DS_murphy", "median"), ("DS_deng", "median"), ("DS_agree", "MoNIG"),
         ("DSfix_agree", "gate_median"), ("DSfix_agree", "median"), ("DSfix_dempster", "median"), ("DSfix_deng", "median")]  # last 4: exploratory
SETTINGS = [("step", 2), ("step", 5), ("step", 10), ("spikes", 2), ("spikes", 5), ("spikes", 10), ("drift", 2),
            ("drift", 5), ("drift", 10), ("stuck", 0), ("maj_step", 5), ("maj_drift", 5)]


def load(system):
    files = sorted(RES.glob("intel_*.json")) if system == "Intel" else sorted(RES.glob("s8_D*.json"))
    cells, base, sec_c, sec_b, info = [], {}, [], {}, []
    for f in files:
        d = json.loads(f.read_text())
        info.append(d["info"])
        for b in d["base"]:
            base[(b["run"], b["win"])] = b
        cells += d["cells"]
        if "secondary" in d:
            for b in d["secondary"]["base"]:
                sec_b[(b["run"], b["win"])] = b
            sec_c += d["secondary"]["cells"]
    return cells, base, sec_c, sec_b, info


def table(cells, base, rules, metric="rmse"):
    """Excess metric per cell and rule; cluster = window id."""
    out = {}
    for c in cells:
        key = (c["type"], c["m"])
        b = base[(c["run"], c["win"])][metric]
        out.setdefault(key, {"cl": [], **{r: [] for r in rules}})
        out[key]["cl"].append(c["win"])
        for r in rules:
            out[key][r].append(c[metric][r] - b[r])
    return {k: {kk: np.array(vv) for kk, vv in v.items()} for k, v in out.items()}


def boot(T, rules, rng):
    cl = T["cl"]
    ids, inv = np.unique(cl, return_inverse=True)
    cnt = np.bincount(inv)
    sums = {r: np.bincount(inv, weights=T[r]) for r in rules}
    draws = rng.integers(0, len(ids), (NB, len(ids)))
    w = np.stack([np.bincount(d, minlength=len(ids)) for d in draws])  # (NB, n_clusters) multiplicities
    den = w @ cnt
    mean_b = {r: (w @ sums[r]) / den for r in rules}
    point = {r: float(T[r].mean()) for r in rules}
    return point, mean_b, len(ids)


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def analyse(system, cells, base, rules, pairs, rng):
    R = {}
    for metric in ("rmse", "medae"):
        T = table(cells, base, rules, metric)
        for key in SETTINGS:
            if key not in T:
                continue
            point, mb, ncl = boot(T[key], rules, rng)
            e = {"n_cells": int(len(T[key]["cl"])), "n_clusters": ncl, "excess": point,
                 "pairs": {f"{a}-{b}": {"diff": point[a] - point[b], "ci": ci(mb[a] - mb[b])} for a, b in pairs
                           if a in rules and b in rules}}
            if {"MoNIG", "median", "gate_median"} <= set(rules):
                den = mb["MoNIG"] - mb["gate_median"]
                num = mb["MoNIG"] - mb["median"]
                dci = ci(den)
                pden = point["MoNIG"] - point["gate_median"]
                e["survival"] = {"S": (point["MoNIG"] - point["median"]) / pden if pden != 0 else None,
                                 "ci": ci(num / den) if (dci[0] > 0 or dci[1] < 0) else None, "denominator_ci": dci}
            R.setdefault(metric, {})[f"{key[0]}_{key[1]}"] = e
    # evidence of the injected source and gate firing
    ev = {}
    for key in SETTINGS:
        cc = [c for c in cells if (c["type"], c["m"]) == key]
        if cc:
            ln = np.array([c["lognu_med"] for c in cc])
            ev[f"{key[0]}_{key[1]}"] = {"share_cells_nu_down": float(np.mean(ln < 0)), "median_lognu": float(np.median(ln)),
                                        "q25_lognu": float(np.percentile(ln, 25)), "q75_lognu": float(np.percentile(ln, 75)),
                                        "gate_rate": float(np.mean([c["gate_rate"] for c in cc])),
                                        "bf_fallback_rows": int(sum(c.get("n_bf_fallback", 0) for c in cc))}
    R["evidence"] = ev
    bb = list(base.values())
    R["uninjected_rmse"] = {r: float(np.mean([b["rmse"][r] for b in bb])) for r in rules}
    return R


def check_firstpass():
    """Pre-registered rules must be identical to the first pass (amendment 3)."""
    worst = 0.0
    for f in sorted((RES / "intel_firstpass").glob("intel_*.json")):
        a, b = json.loads(f.read_text()), json.loads((RES / f.name).read_text())
        for ca, cb in zip(a["cells"], b["cells"]):
            for r, v in ca["rmse"].items():
                worst = max(worst, abs(v - cb["rmse"][r]))
    return worst


def verdicts(S):
    V = {}
    for sysname, R in S.items():
        if sysname.endswith("secondary") or not isinstance(R, dict) or "evidence" not in R:
            continue
        ev, rm = R["evidence"], R["rmse"]
        h1 = []
        for k in ("step_5", "step_10"):
            h1.append(ev[k]["share_cells_nu_down"] < 0.75)
        fals = any(ev[k]["share_cells_nu_down"] >= 0.75 and ev[k]["median_lognu"] < -np.log(2) for k in ("step_5", "step_10"))
        p = rm["step_10"]["pairs"]
        V[sysname] = {
            "H1": {"supported": bool(all(h1)), "falsified": bool(fals),
                   "share_down": {k: ev[k]["share_cells_nu_down"] for k in ("step_5", "step_10")}},
            "H2": {"supported": bool(p["MoNIG-median"]["ci"][0] > 0), **p["MoNIG-median"]},
            "H3": {"supported": bool(all((rm[k]["survival"]["S"] or -1) >= 0.8 for k in ("step_10", "spikes_10"))),
                   "S": {k: rm[k]["survival"] for k in ("step_10", "spikes_10")}},
            "H4a": {"supported": bool(p["DS_dempster-median"]["ci"][0] > 0), **p["DS_dempster-median"]},
            "H4b": {"supported": bool(p["DS_agree-gate_median"]["ci"][1] < 0.2 * p["MoNIG-gate_median"]["diff"]),
                    "margin": 0.2 * p["MoNIG-gate_median"]["diff"], **p["DS_agree-gate_median"]},
            "H5": {"supported": bool(rm["maj_step_5"]["pairs"]["MoNIG-median"]["ci"][0] <= 0),
                   "median_minus_MoNIG": -rm["maj_step_5"]["pairs"]["MoNIG-median"]["diff"],
                   "ci_MoNIG_minus_median": rm["maj_step_5"]["pairs"]["MoNIG-median"]["ci"]},
        }
    return V


def fmt(x, nd=2):
    return f"{x:.{nd}f}" if abs(x) < 1000 else f"{x:,.0f}"


def markdown(S, V):
    L = ["# Exp. 48 results (generated by analyze48.py; fixed analysis of PREREGISTRO_v11.md)", ""]
    for sysname in ("Intel", "SensEURCity"):
        R = S[sysname]
        L += [f"## {sysname}", "", "Mean excess RMSE over the uninjected window (cells; window-cluster bootstrap 95 % CI for pairs).", ""]
        L.append("| setting | cells | " + " | ".join(CORE) + " | nu down | gate rate |")
        L.append("|---" * (len(CORE) + 4) + "|")
        for k, e in R["rmse"].items():
            ev = R["evidence"][k]
            L.append(f"| {k} | {e['n_cells']} | " + " | ".join(fmt(e["excess"][r]) for r in CORE)
                     + f" | {ev['share_cells_nu_down']:.2f} | {ev['gate_rate']:.2f} |")
        L += ["", "Pairs (excess RMSE difference, 95 % CI):", ""]
        L.append("| setting | " + " | ".join(f"{a}-{b}" for a, b in PAIRS) + " | survival S |")
        L.append("|---" * (len(PAIRS) + 2) + "|")
        for k, e in R["rmse"].items():
            s = e.get("survival", {})
            sv = "-" if s.get("S") is None else fmt(s["S"]) + (f" [{fmt(s['ci'][0])}, {fmt(s['ci'][1])}]" if s.get("ci") else " (den. CI has 0)")
            L.append(f"| {k} | " + " | ".join(f"{fmt(e['pairs'][f'{a}-{b}']['diff'])} [{fmt(e['pairs'][f'{a}-{b}']['ci'][0])}, {fmt(e['pairs'][f'{a}-{b}']['ci'][1])}]"
                                            for a, b in PAIRS) + f" | {sv} |")
        L += ["", "Uninjected RMSE (mean over windows): " + ", ".join(f"{r} {fmt(v, 3)}" for r, v in R["uninjected_rmse"].items()), ""]
    if "SensEURCity_secondary" in S:
        R = S["SensEURCity_secondary"]
        L += ["## SensEURCity seed 0, learned fusions (secondary)", "", "| setting | " + " | ".join(SEC) + " |", "|---" * (len(SEC) + 1) + "|"]
        for k, e in R["rmse"].items():
            L.append(f"| {k} | " + " | ".join(fmt(e["excess"][r]) for r in SEC) + " |")
        L += ["", "Uninjected RMSE: " + ", ".join(f"{r} {fmt(v, 3)}" for r, v in R["uninjected_rmse"].items()), ""]
    L += ["## Verdicts", "", "```", json.dumps(V, indent=1), "```"]
    return "\n".join(L)


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    S = {}
    for sysname, key in (("Intel", "Intel"), ("SensEURCity", "s8")):
        cells, base, sc, sb, info = load(sysname)
        S[sysname] = analyse(sysname, cells, base, CORE, PAIRS, rng)
        S[sysname]["info"] = info
        if sc:
            S["SensEURCity_secondary"] = analyse("sec", sc, sb, SEC, [("MoNIG_full", "gate_median"), ("RBA_all", "gate_median"),
                                                                     ("RBA_trainrows", "gate_median"), ("MoNIG_full", "median")], rng)
    V = verdicts(S)
    V["firstpass_maxabs_diff_intel"] = check_firstpass()
    (RES / "summary48.json").write_text(json.dumps({"summary": S, "verdicts": V}, indent=1, default=str))
    (RES / "RESULTS48.md").write_text(markdown(S, V), encoding="utf-8")
    print(json.dumps(V, indent=1))
