"""Gate + median fallback (every source rejected -> plain median), from the per-cell summaries of 48b (validity flags
computed at run time; the per-row dumps store the gate mask after the fallback, so they cannot be used for this).
Output: results/48b/gate_fallback48b.json"""
import glob
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent / "results/48b"
out = {}
perwin = {}
for net, pat in (("Intel", "intel_*[0-9].json"), ("SensEURCity", "s8_D*_seed?.json")):
    base, wins, step = [], [], []
    for fp in sorted(glob.glob(str(R / pat))):
        J = json.load(open(fp))
        for b in J["base"]:
            base.append(1 - b["extra"]["gate_median"]["valid"])
            wins.append(b["win"])
            if b["extra"]["gate_median"]["valid"] < 1:
                perwin.setdefault(net, {}).setdefault(b["win"], []).append(1 - b["extra"]["gate_median"]["valid"])
        step += [1 - c["extra"]["gate_median"]["valid"] for c in J["cells"] if c["type"] == "step" and c["m"] == 10]
    base, step = np.array(base), np.array(step)
    aff = base > 0
    out[net] = dict(clean_rate=float(base.mean()), clean_windows=int(len(base)), clean_windows_affected=int(aff.sum()),
                    clean_distinct_windows_affected=sorted({w for w, a in zip(wins, aff) if a}),
                    clean_max_share=float(base.max()),
                    clean_mean_share_in_affected=float(base[aff].mean()) if aff.any() else 0.0,
                    step10_rate=float(step.mean()), step10_cells_affected=int((step > 0).sum()), step10_cells=int(len(step)),
                    step10_max_share=float(step.max()),
                    clean_share_by_window={w: [float(x) for x in v] for w, v in perwin.get(net, {}).items()})
(R / "gate_fallback48b.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
