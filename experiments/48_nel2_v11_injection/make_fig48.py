"""Figure 1 of v11: mean excess RMSE by fault size, per network and fault type (from results/summary48.json)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "results/summary48.json").read_text())["summary"]
RULES = [("MoNIG", "MoNIG (evidence-weighted)", "#2a78d6", "o", "-"),
         ("DS_dempster", "Dempster, no discount", "#6250d6", "v", "--"),
         ("median", "Median", "#eb6834", "s", "-"),
         ("gate_median", "Gate + median", "#1baf7a", "D", "-"),
         ("DS_agree", "Agreement-discounted Dempster", "#eda100", "^", ":"),
         ("DSfix_agree", "Agreement-discounted Dempster, fixed-sd masses†", "#e87ba4", "P", "-.")]
TYPES = [("step", "Step"), ("spikes", "Spikes (5 % of rows)"), ("drift", "Linear drift")]
UNITS = {"Intel": "°C", "SensEURCity": "µg/m³"}

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9})
fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.6), sharex=True)
for i, sysname in enumerate(("Intel", "SensEURCity")):
    R = S[sysname]["rmse"]
    for j, (typ, lab) in enumerate(TYPES):
        ax = axes[i, j]
        for code, name, col, mk, ls in RULES:
            ys = [R[f"{typ}_{m}"]["excess"][code] for m in (2, 5, 10)]
            ax.plot([2, 5, 10], ys, color=col, marker=mk, ls=ls, lw=1.6, ms=5, label=name)
        ax.set_yscale("symlog", linthresh=0.1)
        ax.axhline(0, color="#999999", lw=0.6)
        ax.grid(axis="y", color="#e5e5e5", lw=0.5)
        ax.set_xticks([2, 5, 10])
        if i == 0:
            ax.set_title(lab, fontsize=9)
        if j == 0:
            ax.set_ylabel(f"{'Building network' if sysname == 'Intel' else 'SensEURCity'}\nexcess RMSE ({UNITS[sysname]})")
        if i == 1:
            ax.set_xlabel("fault size m (training SDs)")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.1, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(HERE / f"results/fig48_excess.{ext}", dpi=300)
print("saved")
