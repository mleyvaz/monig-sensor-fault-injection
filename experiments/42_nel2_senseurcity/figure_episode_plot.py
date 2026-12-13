"""Illustrative figure of Study 8 (descriptive; declared in the paper as an illustration chosen after the results were
known). Reads results_episode/episode_rows.npz written by figure_episode.py (rerun of D2 seed 0, reproduction checked).
Left: unit 64876C, window centred on its longest run of consecutive flagged minutes (rule fixed before plotting).
Right: window centred on the fault-row minute with MoNIG's largest error in the same run.
python figure_episode_plot.py <output pdf>"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

UNITS = sorted(p.stem for p in (Path(__file__).parent / "cache").glob("*.npz"))
HERE = Path(__file__).parent
d = np.load(HERE / "results_episode/episode_rows.npz")
tt, Y, F, G, V, keep = d["t"], d["y"], d["F"], d["G"], d["V"], d["keep"]
loc, ale, epi, gm = d["monig_loc"], d["monig_ale"], d["monig_epi"], d["gate_median"]
nf = F.sum(1)
fr = (nf >= 1) & (nf <= 6)


def window_longest(k):
    idx = np.where(F[:, k])[0]
    runs = np.split(idx, np.where(np.diff(tt[idx]) > 1)[0] + 1)
    best = max(runs, key=len)
    return best[len(best) // 2]


k1 = UNITS.index("64876C")
c1 = window_longest(k1)
i2 = np.where(fr)[0][np.argmax(np.abs(loc - Y)[fr])]
k2 = int(np.where(F[i2])[0][0])
panels = [(k1, c1, 180, "A: unit %s, longest flagged run" % UNITS[k1]),
          (k2, i2, 60, "B: unit %s, minute of MoNIG's largest error" % UNITS[k2])]
fig, ax = plt.subplots(3, 2, figsize=(7.2, 6.6), sharex="col", gridspec_kw={"height_ratios": [2.0, 1, 1]})
info = {}
for j, (k, c, half, title) in enumerate(panels):
    w = np.arange(max(0, c - half), min(len(tt), c + half + 1))
    m = np.arange(len(w), dtype=float)  # consecutive test rows (minutes with all units present)
    fl = F[w, k]
    oth = np.delete(np.arange(len(UNITS)), k)
    a0 = ax[0, j]
    lo, hi = np.percentile(G[w][:, oth], 10, 1), np.percentile(G[w][:, oth], 90, 1)
    ylo, yhi = -15.0, float(max(np.max(Y[w]), np.max(gm[w]), np.median(hi)) + 40)
    lo, hi = np.clip(lo, ylo, yhi), np.clip(hi, ylo, yhi)
    for x in m[fl]:
        a0.axvspan(x - 0.5, x + 0.5, color="0.85", lw=0, zorder=0)
    a0.fill_between(m, lo, hi, color="0.7", alpha=0.5, lw=0, label="Other units (10th--90th pct.)")
    a0.plot(m, Y[w], color="black", lw=1.5, label="Reference analyser")
    a0.plot(m, np.clip(G[w, k], ylo, yhi), color="tab:red", lw=0.8, label="Flagged unit (clipped)")
    a0.plot(m, np.clip(loc[w], ylo, yhi), color="tab:blue", lw=1.0, ls=":", label="MoNIG")
    a0.plot(m, gm[w], color="tab:green", lw=1.2, ls="--", label="Gate + median")
    off = (loc[w] < ylo) | (loc[w] > yhi)
    for x, v in zip(m[off], loc[w][off]):
        a0.annotate("MoNIG %s" % format(round(v), ","), (x, yhi if v > yhi else ylo), xytext=(-60, 6),
                    textcoords="offset points", fontsize=6, color="tab:blue")
    a0.set_ylim(ylo, yhi)
    a0.set_title(title, fontsize=8)
    if j == 0:
        a0.set_ylabel("NO$_2$ ($\mu$g m$^{-3}$)")
        a0.legend(fontsize=6, loc="upper left", frameon=False, ncol=2)
    a1 = ax[1, j]
    a1.semilogy(m, V[w, k], color="tab:red", lw=0.8, label="Flagged unit")
    a1.semilogy(m, np.median(V[w][:, oth], 1), color="0.3", lw=0.8, label="Median of the others")
    if j == 0:
        a1.set_ylabel(r"Evidence $\nu$")
        a1.legend(fontsize=6, loc="lower right", frameon=False)
    a2 = ax[2, j]
    a2.semilogy(m, ale[w], color="tab:purple", lw=0.8, label="aleatoric")
    a2.semilogy(m, epi[w], color="tab:orange", lw=0.8, ls="--", label="epistemic")
    a2.set_xlabel("Test minutes from start of window")
    if j == 0:
        a2.set_ylabel("MoNIG variance")
        a2.legend(fontsize=6, loc="upper right", frameon=False)
    info["AB"[j]] = {"unit": UNITS[k], "rows": int(len(w)), "flagged": int(fl.sum()),
                     "nu_ratio_flagged_median": float(np.median(V[w][fl, k] / np.median(V[w][fl][:, oth], 1))),
                     "nu_ratio_max": float(np.max(V[w][fl, k] / np.median(V[w][fl][:, oth], 1))),
                     "monig_abs_err_flagged_median": float(np.median(np.abs(loc[w][fl] - Y[w][fl]))),
                     "monig_abs_err_flagged_max": float(np.max(np.abs(loc[w][fl] - Y[w][fl]))),
                     "gate_median_abs_err_flagged_max": float(np.max(np.abs(gm[w][fl] - Y[w][fl]))),
                     "unit_pred_flagged_median": float(np.median(G[w][fl, k]))}
fig.tight_layout()
fig.savefig(sys.argv[1])
(HERE / "results_episode/episode_plot_info.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
