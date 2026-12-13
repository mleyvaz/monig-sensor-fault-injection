"""Illustrative figure for Study 8 (descriptive; declared in the paper as an illustration, not as evidence).

The unit (64876C) and the run (direction D2, seed 0, the first seed of the direction with most fault rows) were fixed
before the figure was drawn; the window is centred on that unit's longest run of consecutive flagged minutes in the
test period. The script re-runs D2 seed 0 of run.py with the same seeds into results_episode/, checks that every
fault-row RMSE reproduces results/D2_seed0.json, saves the per-row source outputs, MoNIG output and gate mask, and plots
(a) the source predictions, MoNIG and gate + median against the reference, (b) the evidence nu of the flagged unit and
of the healthy units, (c) MoNIG's aleatoric and epistemic variances.
python figure_episode.py <output pdf>"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import run as R  # noqa: E402

UNIT, DIRECTION, SEED = "64876C", "D2", 0
HERE = Path(__file__).parent
cap = {}
_orig_fuse, _orig_nanmedian = R.monig_fuse, np.nanmedian


def spy_fuse(G, V, A, B):
    M = _orig_fuse(G, V, A, B)
    cap.update(G=G.copy(), V=V.copy(), A=A.copy(), B=B.copy(), M={k: v.copy() for k, v in M.items()})
    return M


def spy_nanmedian(x, *a, **k):  # run.py calls np.nanmedian only once, on the gate-masked source predictions
    if isinstance(x, np.ndarray) and x.ndim == 2 and "keep" not in cap:
        cap["keep"] = np.isfinite(x)
    return _orig_nanmedian(x, *a, **k)


R.monig_fuse = spy_fuse
np.nanmedian = spy_nanmedian
D = R.load()
out = HERE / "results_episode"
out.mkdir(exist_ok=True)
R.OUT = out
res = R.run(DIRECTION, SEED, D)
np.nanmedian = _orig_nanmedian
ref = json.loads((HERE / f"results/{DIRECTION}_seed{SEED}.json").read_text())
diff = max(abs(res["rmse"][m][g] - ref["rmse"][m][g]) for m in ref["rmse"] for g in ("fault", "clean"))
print("reproduction max abs diff (fault and clean RMSE, all rules):", diff)

# rebuild the test rows exactly as run.py does
te_ph = 1 if DIRECTION == "D2" else 2
common = None
for u in R.UNITS:
    d = D[u]
    ok = (d["phase"] == te_ph) & np.isfinite(d["X"]).all(1) & ~d["warm"]
    common = set(d["t"][ok]) if common is None else common & set(d["t"][ok])
tt = np.array(sorted(common))
F, Y = [], None
for u in R.UNITS:
    d = D[u]
    pos = {t: i for i, t in enumerate(d["t"])}
    ii = np.array([pos[t] for t in tt])
    F.append(d["fault"][ii])
    Y = d["y"][ii].astype(float) if Y is None else Y
F = np.column_stack(F)
G, V, M, keep = cap["G"], cap["V"], cap["M"], cap["keep"]
gate_median = _orig_nanmedian(np.where(keep, G, np.nan), 1)
assert abs(np.sqrt(np.mean((M["loc"] - Y)[(F.sum(1) >= 1) & (F.sum(1) <= 6)] ** 2)) - ref["rmse"]["MoNIG"]["fault"]) < 1e-6
fr = (F.sum(1) >= 1) & (F.sum(1) <= 6)
assert abs(np.sqrt(np.mean((gate_median - Y)[fr] ** 2)) - ref["rmse"]["gate_median"]["fault"]) < 1e-6
np.savez_compressed(out / "episode_rows.npz", t=tt, y=Y, F=F, G=G, V=V, A=cap["A"], B=cap["B"], keep=keep,
                    monig_loc=M["loc"], monig_ale=M["ale"], monig_epi=M["epi"], gate_median=gate_median)

k = R.UNITS.index(UNIT)
f = F[:, k]
idx = np.where(f)[0]
runs = np.split(idx, np.where(np.diff(tt[idx]) > 1)[0] + 1)
best = max(runs, key=len)
c = best[len(best) // 2]
w = np.arange(max(0, c - 180), min(len(tt), c + 180))
hrs = (tt[w] - tt[w][0]) / 60.0
fl = f[w]
others = np.delete(np.arange(len(R.UNITS)), k)

fig, ax = plt.subplots(3, 1, figsize=(6.5, 7.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1, 1]})
a0 = ax[0]
for x in hrs[fl]:
    a0.axvspan(x - 1 / 120, x + 1 / 120, color="0.88", lw=0)
lo_h, hi_h = G[w][:, others].min(1), G[w][:, others].max(1)
a0.fill_between(hrs, lo_h, hi_h, color="0.75", alpha=0.6, lw=0, label="Range of the 13 other units")
a0.plot(hrs, Y[w], color="black", lw=1.6, label="Reference analyser")
a0.plot(hrs, G[w][:, k], color="tab:red", lw=0.9, label=f"Unit {UNIT} (source prediction)")
a0.plot(hrs, M["loc"][w], color="tab:blue", lw=1.0, ls=":", label="MoNIG")
a0.plot(hrs, gate_median[w], color="tab:green", lw=1.2, ls="--", label="Gate + median")
yl = np.nanpercentile(np.r_[Y[w], lo_h, hi_h], [0.5, 99.5])
span = yl[1] - yl[0]
a0.set_ylim(yl[0] - 0.3 * span, yl[1] + 1.2 * span)
a0.set_ylabel("NO$_2$ (ppb)")
a0.legend(fontsize=6.5, loc="upper left", frameon=False, ncol=2)
a0.text(0.99, 0.97, "(a)", transform=a0.transAxes, ha="right", va="top")
a1 = ax[1]
a1.semilogy(hrs, V[w][:, k], color="tab:red", lw=0.9, label=f"Unit {UNIT}")
a1.semilogy(hrs, np.median(V[w][:, others], 1), color="0.3", lw=0.9, label="Median of the other units")
a1.set_ylabel(r"Evidence $\nu$")
a1.legend(fontsize=6.5, loc="best", frameon=False)
a1.text(0.99, 0.95, "(b)", transform=a1.transAxes, ha="right", va="top")
a2 = ax[2]
a2.semilogy(hrs, M["ale"][w], color="tab:purple", lw=0.9, label="MoNIG aleatoric")
a2.semilogy(hrs, M["epi"][w], color="tab:orange", lw=0.9, ls="--", label="MoNIG epistemic")
a2.set_ylabel("Variance (ppb$^2$)")
a2.set_xlabel("Hours from the start of the window (grey: minutes flagged by the data providers for unit %s)" % UNIT,
              fontsize=7)
a2.legend(fontsize=6.5, loc="best", frameon=False)
a2.text(0.99, 0.95, "(c)", transform=a2.transAxes, ha="right", va="top")
fig.tight_layout()
fig.savefig(sys.argv[1])

med = lambda x: float(np.median(x))  # noqa: E731
info = {"unit": UNIT, "direction": DIRECTION, "seed": SEED, "unit_flagged_minutes_in_test": int(f.sum()),
        "unit_rank_by_flagged_minutes": int(1 + (F.sum(0) > f.sum()).sum()),
        "window_minutes": int(len(w)), "n_flagged_in_window": int(fl.sum()), "longest_flagged_run": int(len(best)),
        "nu_unit_over_median_other_on_flagged": med(V[w][fl, k] / np.median(V[w][fl][:, others], 1)),
        "nu_unit_over_median_other_on_unflagged": med(V[w][~fl, k] / np.median(V[w][~fl][:, others], 1)),
        "unit_abs_err_on_flagged": med(np.abs(G[w][fl, k] - Y[w][fl])),
        "monig_abs_err_on_flagged": med(np.abs(M["loc"][w][fl] - Y[w][fl])),
        "gate_median_abs_err_on_flagged": med(np.abs(gate_median[w][fl] - Y[w][fl])),
        "monig_abs_err_on_unflagged": med(np.abs(M["loc"][w][~fl] - Y[w][~fl])),
        "gate_median_abs_err_on_unflagged": med(np.abs(gate_median[w][~fl] - Y[w][~fl])),
        "gate_removed_unit_on_flagged": float((~keep[w][fl, k]).mean()),
        "monig_ale_flagged_over_unflagged": med(M["ale"][w][fl]) / med(M["ale"][w][~fl]),
        "monig_epi_flagged_over_unflagged": med(M["epi"][w][fl]) / med(M["epi"][w][~fl]),
        "other_flagged_units_in_window": int(F[w][:, others].any(0).sum()),
        "reproduction_diff": diff}
(out / "episode_info.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
