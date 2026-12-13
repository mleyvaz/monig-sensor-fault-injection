"""Amendment 4.12: end-to-end vs post hoc MoNIG (and RELIABLE-BA) on the SAME seed-0 checkpoints, windows and cells
of each SensEURCity direction, from exp. 48 results (no new run). -> results/48b/secondary48.json"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze48b import boot

HERE = Path(__file__).resolve().parent
RULES = ["MoNIG", "MoNIG_full", "RBA_clean", "RBA_all", "RBA_trainrows", "median", "gate_median"]


def main():
    recs, base = [], []
    for d in ("D1", "D2"):
        J = json.loads((HERE / "results" / f"s8_{d}_seed0.json").read_text())["secondary"]
        base += [dict(run=b["run"], win=b["win"], **{f"c_{r}": b["rmse"][r] for r in RULES}) for b in J["base"]]
        recs += [dict(run=c["run"], win=c["win"], setting=f"{c['type']}_{c['m']}", **{f"r_{r}": c["rmse"][r] for r in RULES})
                 for c in J["cells"]]
    C = pd.DataFrame(recs).merge(pd.DataFrame(base), on=["run", "win"])
    for r in RULES:
        C[f"ex_{r}"] = C[f"r_{r}"] - C[f"c_{r}"]
    C["window"] = C["win"]
    out = {"n_cells": {}, "excess": {}, "pairs": {}}
    for setting, S in C.groupby("setting"):
        out["n_cells"][setting] = int(len(S))
        out["excess"][setting] = {r: float(S[f"ex_{r}"].mean()) for r in RULES}
        for a in ("MoNIG_full", "RBA_clean", "RBA_all", "RBA_trainrows", "median"):
            S = S.assign(d=S[f"ex_{a}"] - S["ex_MoNIG"])
            out["pairs"][f"{setting}|{a}-MoNIG"] = boot(S, "d", "window")
    (HERE / "results" / "48b" / "secondary48.json").write_text(json.dumps(out, indent=1))
    for k in ("step_10", "spikes_10", "maj_step_5"):
        print(k, out["n_cells"].get(k), {p: [round(x, 3) for x in v] for p, v in out["pairs"].items() if p.startswith(k + "|")})


if __name__ == "__main__":
    main()
