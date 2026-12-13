"""Amendment 4 analyses (post hoc except 4.9) on exp. 48b, and the 48c confirmation.
python analyze48b.py b   ->  results/48b/summary48b.json, results/48b/RESULTS48b.md
python analyze48b.py c   ->  results/48c/summary48c.json, results/48c/RESULTS48c.md"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):  # memory: one BLAS thread
    os.environ.setdefault(_v, "1")
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
NB = 2000
RULES = ["MoNIG", "mean", "median", "huber", "gate_median", "brooks_iyengar", "DS_dempster", "DS_agree", "DS_agree_val",
         "DS_murphy", "DS_deng", "DSfix_dempster", "DSfix_agree", "DSfix_agree_val", "DScw_agree_val", "DSstat",
         "DSfix_murphy", "DSfix_deng"]
PAIRS = [("MoNIG", "median"), ("MoNIG", "gate_median"), ("median", "gate_median"), ("huber", "median"),
         ("DS_agree", "gate_median"), ("DS_agree_val", "gate_median"), ("DS_dempster", "median"),
         ("DS_murphy", "median"), ("DS_deng", "median"),
         ("DSfix_dempster", "gate_median"), ("DSfix_agree", "gate_median"), ("DSfix_agree_val", "gate_median"),
         ("DScw_agree_val", "gate_median"), ("DSstat", "gate_median"), ("DSfix_agree_val", "median")]
FINE = ["DS_dempster_exact", "DS_dempster_fine", "DS_agree_fine", "DS_agree_val_fine", "DS_murphy_fine", "DS_deng_fine",
        "DSfix_dempster_fine", "DSfix_agree_fine", "DSfix_agree_val_fine", "DScw_agree_val_fine", "DSstat_fine",
        "DSfix_murphy_fine", "DSfix_deng_fine"]
PAIRS_FINE = [("DS_dempster_exact", "median"), ("DS_dempster_fine", "median"), ("DS_murphy_fine", "median"),
              ("DS_deng_fine", "median"), ("DS_agree_fine", "gate_median"), ("DS_agree_val_fine", "gate_median"),
              ("DS_agree_val_fine", "MoNIG"), ("DSfix_dempster_fine", "gate_median"), ("DSfix_agree_fine", "gate_median"),
              ("DSfix_agree_val_fine", "gate_median"), ("DSfix_agree_val_fine", "median"),
              ("DScw_agree_val_fine", "gate_median"), ("DSstat_fine", "gate_median")]


THR = {}  # gate thresholds (validation max |z|, 99.9 % quantile) per system, over runs and sources


def load(folder):
    global RULES, PAIRS
    have_fine = len(list(folder.glob("fine_*.json"))) > 0
    if have_fine and not any(r in RULES for r in FINE):
        first = json.loads(sorted(folder.glob("fine_*.json"))[0].read_text())["cells"]
        avail = set(next(iter(first.values())))  # 48c: only the frames of the confirmation (fixed SD, common SD)
        RULES = RULES + [r for r in FINE if r in avail]
        PAIRS = PAIRS + [(a, b) for a, b in PAIRS_FINE if a in RULES and b in RULES]
    recs, base = [], []
    for f in sorted(folder.glob("*.json")):
        if not (f.name.startswith("intel_") or f.name.startswith("s8_")):
            continue
        system = "Intel" if f.name.startswith("intel") else "SensEURCity"
        J = json.loads(f.read_text())
        THR.setdefault("Intel" if f.name.startswith("intel") else "SensEURCity", []).extend(
            x for r in J["info"]["runs"] if r.get("thr") is not None for x in r["thr"])
        Z = np.load(folder / f.name.replace(".json", "_rows.npz"))
        Fz = json.loads((folder / f"fine_{f.stem}.json").read_text())["cells"] if have_fine else {}

        def add_fine(dst, key):
            if not have_fine:
                return
            for r, v in Fz[key].items():
                dst["rmse"][r], dst["medae"][r] = v["rmse"], v["medae"]
                dst["extra"][r] = {k: v[k] for k in ("p95", "max", "valid", "within_tau", "longest_above_tau")}
        keys = list(Z["keys"])
        day = {}
        for i, k in enumerate(keys):
            if k.endswith("|base"):
                run, win, _ = k.split("|")
                day[(run, win)] = int(np.asarray(Z[f"{i}/day"])[0])
        K = 5 if system == "Intel" else 14
        for b in J["base"]:
            add_fine(b, f"{b['run']}|{b['win']}|base")
            row = dict(system=system, run=b["run"], win=b["win"], K=K, day=day[(b["run"], b["win"])],
                       clean_reject_any=b["clean_reject_any"], clean_reject_src=np.mean(b["clean_reject_src"]))
            for r in RULES:
                row[f"rmse_{r}"] = b["rmse"][r]
                row[f"p95_{r}"] = b["extra"][r]["p95"]
                row[f"max_{r}"] = b["extra"][r]["max"]
                row[f"valid_{r}"] = b["extra"][r]["valid"]
                row[f"tau_{r}"] = b["extra"][r]["within_tau"]
            base.append(row)
        for c in J["cells"]:
            add_fine(c, f"{c['run']}|{c['win']}|{c['type']}|{c['m']}|{'-'.join(map(str, c['units']))}")
            row = dict(system=system, run=c["run"], win=c["win"], K=K, type=c["type"], m=c["m"], setting=f"{c['type']}_{c['m']}",
                       units=tuple(c["units"]), n_units=len(c["units"]), sign=c["sign"],
                       lognu_med=c["lognu_med"], lognu_med_altered=c["lognu_med_altered"], nu_down_cell=c["nu_down_cell"],
                       nu_down_src_share=c["nu_down_src_share"], w_before=c["w_before"], w_after=c["w_after"],
                       w_after_altered=c["w_after_altered"], inj_abs_resid=c["inj_abs_resid"],
                       gate_rate=c["gate_rate"], gate_rate_altered=c["gate_rate_altered"])
            for r in RULES:
                row[f"rmse_{r}"] = c["rmse"][r]
                row[f"p95_{r}"] = c["extra"][r]["p95"]
                row[f"max_{r}"] = c["extra"][r]["max"]
                row[f"valid_{r}"] = c["extra"][r]["valid"]
                row[f"tau_{r}"] = c["extra"][r]["within_tau"]
                row[f"run_{r}"] = c["extra"][r]["longest_above_tau"]
            recs.append(row)
    B = pd.DataFrame(base)
    C = pd.DataFrame(recs)
    C = C.merge(B[["system", "run", "win", "day"] + [f"rmse_{r}" for r in RULES]], on=["system", "run", "win"],
                suffixes=("", "_clean"))
    for r in RULES:
        C[f"ex_{r}"] = C[f"rmse_{r}"] - C[f"rmse_{r}_clean"]
    for D in (B, C):
        D["window"] = D["system"] + "|" + D["win"]  # win already encodes target/origin (Intel) or direction (SensEURCity)
        D["stratum"] = np.where(D["system"] == "Intel", "target " + D["run"].str.split("_").str[0], D["run"].str[:2])
        D["dayc"] = D["system"] + "|" + D["stratum"] + "|" + D["day"].astype(str)
    return B, C


def boot(df, value, cluster, seed=4848, nb=NB, stat=np.mean):
    """Percentile bootstrap over clusters of the cell-level statistic (mean by default)."""
    g = df.groupby(cluster)[value]
    sums, cnts = g.sum().to_numpy(), g.count().to_numpy()
    point = float(stat(df[value].to_numpy()))
    rng = np.random.default_rng(seed)
    n = len(sums)
    idx = rng.integers(0, n, (nb, n))
    if stat is np.mean:
        draws = sums[idx].sum(1) / cnts[idx].sum(1)
    else:
        vals = [grp.to_numpy() for _, grp in g]
        draws = np.array([stat(np.concatenate([vals[j] for j in row])) for row in idx])
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return point, float(lo), float(hi)


def fmt(t, d=2):
    return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def analyse(mode):
    folder = HERE / "results" / ("48b" if mode == "b" else "48c")
    B, C = load(folder)
    out = {"denominators": {}, "pairs": {}, "pairs_day": {}, "pairs_stratum": {}, "abs": {}, "evidence": {},
           "weights": {}, "gate": {}, "H1": {}, "H4b": {}, "confirm": {}}
    md = [f"# Exp. 48{mode} — amendment 4 analyses ({'post hoc' if mode == 'b' else 'confirmation 4.9'})", ""]
    for system in [x for x in ("Intel", "SensEURCity") if x in set(B.system)]:
        Bs, Cs = B[B.system == system], C[C.system == system]
        out["denominators"][system] = dict(windows=int(Bs["win"].nunique()), window_runs=int(len(Bs)),
                                           single_cells_per_setting=int((Cs.setting == "step_10").sum()),
                                           majority_cells_per_setting=int((Cs.setting == "maj_step_5").sum()),
                                           days=int(Bs["dayc"].nunique()))
        md += [f"## {system}", "", f"Denominators: {out['denominators'][system]}", ""]
        # ---- mean excess RMSE / clean RMSE for every setting and rule (for the manuscript tables)
        out.setdefault("excess", {})
        out.setdefault("clean_rmse", {})
        for r in RULES:
            out["clean_rmse"][f"{system}|{r}"] = float(Bs[f"rmse_{r}"].mean())
            for setting in sorted(Cs.setting.unique()):
                D = Cs[Cs.setting == setting]
                out["excess"][f"{system}|{setting}|{r}"] = float(D[f"ex_{r}"].mean())
        # ---- pairs, three cluster definitions
        md += ["### Excess-RMSE differences (mean over cells; 95 % CI: window clusters | day clusters)", "",
               "| setting | " + " | ".join(f"{a}-{b}" for a, b in PAIRS) + " |", "|---" * (len(PAIRS) + 1) + "|"]
        for setting in sorted(Cs.setting.unique()):
            S = Cs[Cs.setting == setting].copy()
            cells = []
            for a, b in PAIRS:
                S["d"] = S[f"ex_{a}"] - S[f"ex_{b}"]
                w, dd = boot(S, "d", "window"), boot(S, "d", "dayc")
                out["pairs"][f"{system}|{setting}|{a}-{b}"] = w
                out["pairs_day"][f"{system}|{setting}|{a}-{b}"] = dd
                cells.append(f"{fmt(w)} \\| [{dd[1]:.2f}, {dd[2]:.2f}]")
                for st in sorted(S.stratum.unique()):
                    out["pairs_stratum"][f"{system}|{st}|{setting}|{a}-{b}"] = boot(S[S.stratum == st], "d", "window")
            md.append(f"| {setting} | " + " | ".join(cells) + " |")
        md.append("")
        # ---- H4b with both scales (step 10)
        S = Cs[Cs.setting == "step_10"]
        gap = float((S["ex_MoNIG"] - S["ex_gate_median"]).mean())
        for code in ("DS_agree", "DS_agree_val", "DSfix_agree", "DSfix_agree_val") + (
                ("DS_agree_fine", "DS_agree_val_fine", "DSfix_agree_fine", "DSfix_agree_val_fine") if "DS_agree_fine" in RULES else ()):
            t = out["pairs"][f"{system}|step_10|{code}-gate_median"]
            out["H4b"][f"{system}|{code}"] = dict(diff=t, bound=0.2 * gap, supported=bool(t[2] < 0.2 * gap))
        out.setdefault("H4a", {})
        for code in ("DS_dempster", "DS_dempster_fine", "DS_dempster_exact"):
            k = f"{system}|step_10|{code}-median"
            if k in out["pairs"]:
                t = out["pairs"][k]
                out["H4a"][f"{system}|{code}"] = dict(diff=t, supported=bool(t[1] > 0))
        md += ["### H4a (step m = 10; Dempster without discount minus median, interval above 0)", ""]
        md += [f"- {k}: {fmt(v['diff'])} -> {'supported' if v['supported'] else 'not supported'}"
               for k, v in out["H4a"].items() if k.startswith(system)] + [""]
        md += ["### H4b criterion (step m = 10; upper bound < 0.2 x (MoNIG - gate+median) gap)", ""]
        md += [f"- {k}: {fmt(v['diff'])}, bound {v['bound']:.3f} -> {'supported' if v['supported'] else 'not supported'}"
               for k, v in out["H4b"].items() if k.startswith(system)] + [""]
        # ---- absolute accuracy and tails
        md += ["### Absolute RMSE (clean / corrupted), p95, max |error|, valid rate, share within tau", "",
               "| setting | rule | clean RMSE | corrupted RMSE | p95 | max | valid | within tau | longest run > tau |",
               "|---|---|---|---|---|---|---|---|---|"]
        for setting in ["clean"] + ["step_10", "spikes_10", "drift_10", "stuck_0", "maj_step_5", "maj_drift_5"]:
            for r in RULES:
                if setting == "clean":
                    D = Bs
                    v = dict(clean=float(D[f"rmse_{r}"].mean()), corrupted=None, p95=float(D[f"p95_{r}"].mean()),
                             max=float(D[f"max_{r}"].max()), valid=float(D[f"valid_{r}"].mean()), tau=float(D[f"tau_{r}"].mean()),
                             run=None)
                else:
                    D = Cs[Cs.setting == setting]
                    v = dict(clean=float(D[f"rmse_{r}_clean"].mean()), corrupted=float(D[f"rmse_{r}"].mean()),
                             p95=float(D[f"p95_{r}"].mean()), max=float(D[f"max_{r}"].max()), valid=float(D[f"valid_{r}"].mean()),
                             tau=float(D[f"tau_{r}"].mean()), run=float(D[f"run_{r}"].mean()))
                out["abs"][f"{system}|{setting}|{r}"] = v
                cor = "" if v["corrupted"] is None else f"{v['corrupted']:.2f}"
                lr = "" if v["run"] is None else f"{v['run']:.1f}"
                md.append(f"| {setting} | {r} | {v['clean']:.2f} | {cor} | {v['p95']:.2f} | {v['max']:.1f} | {v['valid']:.3f} | "
                          f"{v['tau']:.3f} | {lr} |")
        md.append("")
        # ---- evidence response (H1 with intervals; spikes on altered rows; majority)
        md += ["### Evidence response of the injected source(s)", "",
               "| setting | share of cells with falling nu (window CI) (day CI) | share on altered rows | pooled median log ratio | source-cells falling (multi) |",
               "|---|---|---|---|---|"]
        for setting in sorted(Cs.setting.unique()):
            D = Cs[Cs.setting == setting].copy()
            D["down"] = (D["lognu_med"] < 0).astype(float) if not setting.startswith("maj") else D["nu_down_cell"].astype(float)
            D["down_alt"] = (D["lognu_med_altered"] < 0).astype(float)
            w, dd = boot(D, "down", "window"), boot(D, "down", "dayc")
            alt = float(D["down_alt"].mean())
            out["evidence"][f"{system}|{setting}"] = dict(share=w, share_day=dd, share_altered=alt,
                                                          pooled_median=float(D["lognu_med"].median()),
                                                          src_share=float(D["nu_down_src_share"].mean()))
            md.append(f"| {setting} | {fmt(w, 3)} ({dd[1]:.3f}, {dd[2]:.3f}) | {alt:.3f} | {D['lognu_med'].median():.3f} | "
                      f"{D['nu_down_src_share'].mean():.3f} |")
        for setting in ("step_5", "step_10"):
            e = out["evidence"][f"{system}|{setting}"]
            out["H1"][f"{system}|{setting}"] = dict(share=e["share"], share_day=e["share_day"],
                                                    upper_below_075=bool(e["share"][2] < 0.75),
                                                    upper_below_075_day=bool(e["share_day"][2] < 0.75))
        D = Cs[Cs.setting.isin(["step_5", "step_10"])].copy()
        D["down"] = (D["lognu_med"] < 0).astype(float)
        out["H1"][f"{system}|pooled_m>=5"] = dict(share=boot(D, "down", "window"), share_day=boot(D, "down", "dayc"))
        md += ["", f"H1 (share of falling nu, m >= 5 pooled): {fmt(out['H1'][system + '|pooled_m>=5']['share'], 3)}; "
               f"day clusters {fmt(out['H1'][system + '|pooled_m>=5']['share_day'], 3)} (criterion 0.75)", ""]
        # ---- weights
        md += ["### Normalised MoNIG weight of the injected source(s) (median over cells) vs 1/K",
               "", "| setting | 1/K x n | w before | w after | w after (altered rows) | |G_inj - y| median | share: w rose & MoNIG excess > mean excess |",
               "|---|---|---|---|---|---|---|"]
        for setting in sorted(Cs.setting.unique()):
            D = Cs[Cs.setting == setting]
            rose = (D["w_after"] > D["w_before"])
            worse = D["ex_MoNIG"] > D["ex_mean"]
            v = dict(uniform=float((D["n_units"] / D["K"]).iloc[0]), w_before=float(D["w_before"].median()),
                     w_after=float(D["w_after"].median()),
                     w_after_altered=float(D["w_after_altered"].dropna().median()) if D["w_after_altered"].notna().any() else None,
                     resid=float(D["inj_abs_resid"].median()), share_rose=float(rose.mean()),
                     share_rose_and_worse=float((rose & worse).mean()), share_worse_given_rose=float(worse[rose].mean()) if rose.any() else None,
                     share_worse_given_fell=float(worse[~rose].mean()) if (~rose).any() else None)
            out["weights"][f"{system}|{setting}"] = v
            md.append(f"| {setting} | {v['uniform']:.3f} | {v['w_before']:.3f} | {v['w_after']:.3f} | "
                      f"{'' if v['w_after_altered'] is None else round(v['w_after_altered'], 3)} | {v['resid']:.2f} | {v['share_rose_and_worse']:.3f} |")
        md.append("")
        # ---- gate coverage
        th = np.array(THR.get(system, [np.nan]), float)
        out["gate"][f"{system}|thr"] = dict(median=float(np.median(th)), q25=float(np.quantile(th, 0.25)),
                                             q75=float(np.quantile(th, 0.75)))
        out["gate"][f"{system}|clean"] = dict(reject_any=float(Bs["clean_reject_any"].mean()), reject_src=float(Bs["clean_reject_src"].mean()))
        md += ["### Gate", "", f"Clean rows: any source rejected {Bs['clean_reject_any'].mean():.4f}; per source {Bs['clean_reject_src'].mean():.4f}", "",
               "| setting | sign | rejection rate on injected source(s) (window CI) |", "|---|---|---|"]
        for setting in sorted(Cs.setting.unique()):
            for sg in (-1.0, 1.0):
                D = Cs[(Cs.setting == setting) & (Cs.sign == sg)]
                if len(D) == 0:
                    continue
                g = boot(D, "gate_rate", "window")
                out["gate"][f"{system}|{setting}|{int(sg)}"] = g
                md.append(f"| {setting} | {int(sg):+d} | {fmt(g, 3)} |")
        md.append("")
        # ---- confirmation (4.9)
        if mode == "c":
            for setting in ("step_10", "spikes_10"):
                S = Cs[Cs.setting == setting]
                gap = float((S["ex_MoNIG"] - S["ex_gate_median"]).mean())
                t = out["pairs"][f"{system}|{setting}|DSfix_agree_val-gate_median"]
                c1 = bool(t[2] < 0.2 * gap)
                c2 = bool(Bs["rmse_DSfix_agree_val"].mean() <= 1.10 * Bs["rmse_median"].mean())
                out["confirm"][f"{system}|{setting}"] = dict(diff=t, bound=0.2 * gap, C1=c1,
                                                             clean_rmse=float(Bs["rmse_DSfix_agree_val"].mean()),
                                                             clean_rmse_median=float(Bs["rmse_median"].mean()), C2=c2)
                kf = f"{system}|{setting}|DSfix_agree_val_fine-gate_median"
                if kf in out["pairs"]:  # amendment 5: corrected frame, reported alongside (not the verdict)
                    tf = out["pairs"][kf]
                    out.setdefault("confirm_fine", {})[f"{system}|{setting}"] = dict(
                        diff=tf, C1=bool(tf[2] < 0.2 * gap), clean_rmse=float(Bs["rmse_DSfix_agree_val_fine"].mean()),
                        C2=bool(Bs["rmse_DSfix_agree_val_fine"].mean() <= 1.10 * Bs["rmse_median"].mean()))
            md += ["### Confirmation (amendment 4.9)", ""] + [f"- {k}: {v}" for k, v in out["confirm"].items() if k.startswith(system)] + [""]
    # ---- amendment 5 validation of the corrected frame (criteria fixed in the amendment)
    out["fine_validation"] = {}
    for system, pfx in (("Intel", "intel_"), ("SensEURCity", "s8_")):
        files = sorted(folder.glob(f"fine_{pfx}*.json"))
        if not files or system not in set(B.system):
            continue
        tol = 0.05 * float(B[B.system == system]["rmse_median"].mean())
        vals = [json.loads(p.read_text())["validation"] for p in files]
        dk = "dev_dempster_vs_exact" if vals[0].get("dev_dempster_vs_exact") else "dev_fix_dempster_vs_exact"
        p99 = max(v[dk]["p99"] for v in vals)
        p99_fix = max(v["dev_fix_dempster_vs_exact"]["p99"] for v in vals) if "dev_fix_dempster_vs_exact" in vals[0] else None
        n = np.array([v["n_checked_cells"] for v in vals], float)
        conv = {r: float(np.sum([v["convergence_share_within_5pct"][r] for v in vals] * n) / n.sum())
                for r in vals[0]["convergence_share_within_5pct"]}
        out["fine_validation"][system] = dict(
            tol=tol, p99_max_over_files=p99, max_dev=max(v[dk]["max"] for v in vals), masses=dk, p99_fix=p99_fix,
            a_adequate=bool(p99 <= tol), conv=conv, b_adequate={r: bool(c >= 0.95) for r, c in conv.items()},
            n_checked_cells=int(n.sum()), nb_max=max(v["nb_max"] for v in vals), n_capped=sum(v["n_capped"] for v in vals))
        md += [f"### Amendment 5 validation ({system})", "", f"{out['fine_validation'][system]}", ""]
    if mode == "c":
        out["confirmed"] = bool(all(v["C1"] and v["C2"] for v in out["confirm"].values()) and len(out["confirm"]) == 4)
        md += [f"**Confirmed: {out['confirmed']}**", ""]
    (folder / f"summary48{mode}.json").write_text(json.dumps(out, indent=1))
    (folder / f"RESULTS48{mode}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:60]))


if __name__ == "__main__":
    analyse(sys.argv[1] if len(sys.argv) > 1 else "b")
