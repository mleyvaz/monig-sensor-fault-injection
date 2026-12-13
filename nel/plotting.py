"""Paper figures (static PDF + PNG). Palette validated with the dataviz checker:
categorical slots in fixed order; every series also has its own marker and
linestyle plus a legend, so identity is never color alone (end-of-line labels
were dropped because converging curves made them collide)."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK = "#1f1f1e"
MUTED = "#6b6a63"
GRID = "#e4e3dc"
SEQ_BLUE = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#9ec5f4", "#3987e5", "#184f95"])
COMPONENT_STYLE = {
    "I_vac": (SERIES[0], "-", "o"),
    "I_con": (SERIES[1], "--", "s"),
    "I_int": (SERIES[2], "-.", "^"),
}


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_curves_figure(curves, stem: Path) -> None:
    regimes = list(dict.fromkeys(curves["regime"]))
    fig, axes = plt.subplots(1, len(regimes), figsize=(3.2 * len(regimes), 2.8), sharey=True)
    for ax, regime in zip(np.atleast_1d(axes), regimes):
        sub = curves[curves["regime"] == regime]
        for comp, (color, ls, mk) in COMPONENT_STYLE.items():
            c = sub[sub["component"] == comp].sort_values("n_obs_per_source")
            x = c["n_obs_per_source"].to_numpy() + 1
            ax.plot(x, c["mean"], color=color, linestyle=ls, marker=mk, markersize=4, linewidth=2, label=comp)
            ax.fill_between(x, c["mean"] - c["sd"], c["mean"] + c["sd"], color=color, alpha=0.12, linewidth=0)
        ax.set_xscale("log")
        ax.set_title(regime, fontsize=9, color=INK)
        ax.set_xlabel("observations per source + 1", fontsize=8, color=INK)
        ax.set_ylim(-0.03, 1.05)
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel("component value (mean ± sd)", fontsize=8, color=INK)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    _save(fig, stem)


def save_collapse_figure(centroids, regimes, stem: Path) -> None:
    methods = list(dict.fromkeys(m for m, _ in centroids))
    fig, axes = plt.subplots(1, len(methods), figsize=(2.6 * len(methods), 2.8))
    short = [r[:4] for r in regimes]
    vmax = max(
        float(np.linalg.norm(centroids[(m, a)] - centroids[(m, b)]))
        for m in methods for a, b in combinations(regimes, 2)
    )
    for ax, m in zip(axes, methods):
        D = np.zeros((len(regimes), len(regimes)))
        for i, a in enumerate(regimes):
            for j, b in enumerate(regimes):
                D[i, j] = np.linalg.norm(centroids[(m, a)] - centroids[(m, b)])
        ax.imshow(D, cmap=SEQ_BLUE, vmin=0, vmax=vmax)
        for i in range(len(regimes)):
            for j in range(len(regimes)):
                ax.text(j, i, f"{D[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if D[i, j] > 0.55 * vmax else INK)
        ax.set_xticks(range(len(regimes)), short, fontsize=7, color=INK)
        ax.set_yticks(range(len(regimes)), short, fontsize=7, color=INK)
        ax.set_title(m.replace("_", " "), fontsize=9, color=INK)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Distance between regime centroids (high evidence)", fontsize=9, color=INK, y=1.02)
    fig.tight_layout()
    _save(fig, stem)


def save_bar_ci_figure(labels, estimates, lows, highs, ylabel: str, stem: Path, title: str = "") -> None:
    fig, ax = plt.subplots(figsize=(0.9 * len(labels) + 1.5, 2.8))
    x = np.arange(len(labels))
    est = np.asarray(estimates)
    err = np.vstack([est - np.asarray(lows), np.asarray(highs) - est])
    ax.bar(x, est, width=0.6, color=SERIES[0], edgecolor="white", linewidth=2)
    ax.errorbar(x, est, yerr=err, fmt="none", ecolor=INK, capsize=3, linewidth=1)
    for xi, e in zip(x, est):
        ax.text(xi, e + 0.01, f"{e:.3f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x, labels, fontsize=8, color=INK, rotation=20, ha="right")
    ax.set_ylabel(ylabel, fontsize=8, color=INK)
    if title:
        ax.set_title(title, fontsize=9, color=INK)
    _style(ax)
    fig.tight_layout()
    _save(fig, stem)
