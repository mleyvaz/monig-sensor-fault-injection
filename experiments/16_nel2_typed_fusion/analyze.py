"""Hypothesis verdicts of experiment 16 (PREREGISTRATION.md) -> results/nel2_typed_fusion/summary.json."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "results" / "nel2_typed_fusion"
out = {}
for name, conf in (("synthetic", "conflict"), ("intel", "fault")):
    raw = json.loads((D / f"{name}.json").read_text())
    R = raw if isinstance(raw, list) else raw["per_seed"]
    h = {}
    h["H1"] = sum(r["rmse"]["TEF"][conf] < r["rmse"]["MoNIG"][conf] and r["ci_TEF_minus_MoNIG_conflict"][1] < 0 for r in R)
    h["H2"] = sum(r["rmse"]["TEF"]["all"] <= 1.02 * min(r["rmse"]["MoNIG"]["all"], r["rmse"]["median"]["all"]) for r in R)
    h["H3"] = sum(abs(r["coverage90"]["TEF"][conf] - 0.9) < abs(r["coverage90"]["MoNIG"][conf] - 0.9) for r in R)
    h["H4"] = sum(r["ale_ratio"]["MoNIG"] >= 2 and 0.8 <= r["ale_ratio"]["TEF"] <= 1.25 for r in R)
    h["H5"] = sum(r["auroc_conflict_vs_clean"]["Q"] >= r["auroc_conflict_vs_clean"]["MoNIG_ale"] for r in R)
    out[name] = {"seeds_supporting": h, "verdict": {k: ("supported" if v >= 4 else "not supported") for k, v in h.items()}}
    regs = list(R[0]["rmse"]["MoNIG"])
    out[name]["mean_rmse"] = {m: {g: float(np.mean([r["rmse"][m][g] for r in R])) for g in regs} for m in R[0]["rmse"]}
    out[name]["mean_coverage90"] = {m: {g: float(np.mean([r["coverage90"][m][g] for r in R])) for g in r["coverage90"][m]}
                                    for m in R[0]["coverage90"] for r in R[:1]}
    out[name]["ale_ratio"] = {k: [r["ale_ratio"][k] for r in R] for k in ("MoNIG", "TEF")}
    out[name]["auroc"] = {k: float(np.mean([r["auroc_conflict_vs_clean"][k] for r in R])) for k in R[0]["auroc_conflict_vs_clean"]}
    out[name]["flag_rate"] = {g: float(np.mean([r["flag_rate"][g] for r in R])) for g in R[0]["flag_rate"]}
    out[name]["c"] = [r["c"] for r in R]
raw = json.loads((D / "airquality.json").read_text())["per_seed"]
out["airquality"] = {"mean_rmse": {m: float(np.mean([r["rmse"][m]["all"] for r in raw])) for m in raw[0]["rmse"]},
                     "mean_coverage90": {m: float(np.mean([r["coverage90"][m]["clean"] for r in raw])) for m in raw[0]["coverage90"]},
                     "flag_rate": float(np.mean([r["flag_rate"]["clean"] for r in raw])), "c": [r["c"] for r in raw]}
(D / "summary.json").write_text(json.dumps(out, indent=1))
for n in ("synthetic", "intel"):
    print(n, out[n]["seeds_supporting"])
