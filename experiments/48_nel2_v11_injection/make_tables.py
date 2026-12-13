"""Writes every table of the article (Tables 1-5) and of its supplement (Tables S1-S10) from the recorded summaries.
python make_tables.py  ->  results/TABLES.md          (no data or training needed; a few seconds)
Reads results/summary48.json, results/48b/{summary48b,grid48,secondary48}.json and results/48c/summary48c.json.
The table functions below are the ones that generated the manuscript."""
import json
import re
from pathlib import Path

E48 = Path(__file__).resolve().parent / "results"


NET = {"Intel": "building network", "SensEURCity": "SensEURCity"}


UNIT = {"Intel": "°C", "SensEURCity": "µg/m³"}


SETTING_NAME = {"step": "Step", "spikes": "Spikes", "drift": "Drift", "stuck": "Stuck", "maj_step": "Majority step",
                "maj_drift": "Majority drift"}


def f(x, nd=2):
    if x is None:
        return "–"
    if abs(x) >= 100:
        return f"{x:,.0f}"
    if abs(x) >= 10:
        return f"{x:.1f}"
    out = f"{x:.{nd}f}"
    return out[1:] if out.startswith("-") and float(out) == 0 else out


_B = None  # set by build_r1: all paired intervals then come from the single 48b bootstrap (same data as exp. 48)


def pair(S, sysname, key, name):
    k = f"{sysname}|{key}|{name}"
    if _B is not None and k in _B["pairs"]:
        d, lo, hi = _B["pairs"][k]
        return {"diff": d, "ci": [lo, hi]}
    return S[sysname]["rmse"][key]["pairs"][name]


def lo(d):
    return min(d[k] for k in ("DS_dempster", "DS_agree", "DS_murphy", "DS_deng"))


def hi(d):
    return max(d[k] for k in ("DS_dempster", "DS_agree", "DS_murphy", "DS_deng"))


def verdict_rows(S, V):
    lab = {
        "H1": "H1 Evidence does not fall reliably (step, m ≥ 5)",
        "H2": "H2 MoNIG worse than median (step, m = 10)",
        "H3": "H3 Survival ratio S ≥ 0.8 (step and spikes, m = 10)",
        "H4a": "H4a Dempster, no discount, worse than median",
        "H4b": "H4b Agreement discounting non-inferior to gate + median",
        "H5": "H5 Median loses its advantage (majority step)",
    }
    rows = []
    for h, txt in lab.items():
        cells = []
        for sysname in ("Intel", "SensEURCity"):
            v = V[sysname][h]
            ok = "Supported" if v["supported"] else "Not supported"
            if h == "H1":
                det = ", ".join(f"{100 * x:.0f} %" for x in v["share_down"].values())
            elif h == "H3":
                det = "S = " + ", ".join(f(x["S"]) for x in v["S"].values())
            elif h == "H5":
                c5 = pair(S, sysname, "maj_step_5", "MoNIG-median")["ci"] if _B is not None else v["ci_MoNIG_minus_median"]
                det = f"{f(c5[0])} to {f(c5[1])}"
            elif h == "H2" and _B is not None:
                p2 = pair(S, sysname, "step_10", "MoNIG-median")
                det = f"{f(p2['diff'])} [{f(p2['ci'][0])}, {f(p2['ci'][1])}]"
            else:
                det = f"{f(v['diff'])} [{f(v['ci'][0])}, {f(v['ci'][1])}]"
            cells.append(f"{ok} ({det})")
        rows.append([txt] + cells)
    return rows


SYS = ("Intel", "SensEURCity")


R1_RULES = [("MoNIG", "MoNIG"), ("mean", "Mean"), ("median", "Median"), ("huber", "Huber"),
            ("gate_median", "Gate + median"), ("brooks_iyengar", "B–I"), ("DS_dempster_fine", "Demp-ster"),
            ("DS_murphy_fine", "Murphy"), ("DS_deng_fine", "Deng"), ("DS_agree_val_fine", "Agree. disc."),
            ("DSfix_agree_val_fine", "Agree. disc.†")]


FIXED = [("DSfix_dempster_fine", "Fixed SD, no discount"), ("DSfix_agree_fine", "Fixed SD, agreement (test-row $c_k$)"),
         ("DSfix_agree_val_fine", "Fixed SD, agreement (validation $c_k$)"),
         ("DScw_agree_val_fine", "Common SD, agreement (validation $c_k$)"),
         ("DSstat_fine", "Fixed SD, static reliability")]


def cap(x):
    return x[0].upper() + x[1:]


def t3(t, nd=2):
    """(point, lo, hi) -> 'p [lo, hi]'."""
    return f"{f(t[0], nd)} [{f(t[1], nd)}, {f(t[2], nd)}]"


def pct(x, nd=0):
    return f"{100 * x:.{nd}f}"


def xb(B, s, setting, r):
    return B["excess"][f"{s}|{setting}|{r}"]


def pb(B, s, setting, a, b):
    return B["pairs"][f"{s}|{setting}|{a}-{b}"]


def r1_main_rows(S, B, s, keys):
    rows = []
    for k in keys:
        typ, m = k.rsplit("_", 1)
        e = B["evidence"][f"{s}|{k}"]
        rows.append([SETTING_NAME[typ], m if m != "0" else "–", pct(e["share"][0]),
                     pct(S[s]["evidence"][k]["gate_rate"])] + [f(xb(B, s, k, r)) for r, _ in R1_RULES])
    return rows


def r1_main_tables(d, S, B):
    keys = ["step_2", "step_5", "step_10", "spikes_10", "drift_10", "stuck_0", "maj_step_5", "maj_drift_5"]
    widths = [1.7, 0.6, 1.0, 1.0] + [1.16] * len(R1_RULES)
    hdr = ["Fault", "m", "ν down (%)", "Gate (%)"] + [n for _, n in R1_RULES]
    den = {s: B["denominators"][s] for s in SYS}
    d.red_all = True
    d.table(f"Mean excess RMSE (°C) in the {NET['Intel']} ({den['Intel']['single_cells_per_setting']:,} cells per "
            f"single-source setting; {den['Intel']['majority_cells_per_setting']} per majority setting). ν down: cells in "
            "which the injected source's evidence fell (several sources: median over them); Gate: share of injected rows "
            "removed by the gate. Belief-function rules on the corrected frame; agreement scale $c_k$ from validation "
            "rows. †Fixed-SD masses (exploratory)", hdr, r1_main_rows(S, B, "Intel", keys), widths, size=7)
    d.table(f"Mean excess RMSE (µg/m³) in SensEURCity ({den['SensEURCity']['single_cells_per_setting']:,} cells per "
            f"single-source setting; {den['SensEURCity']['majority_cells_per_setting']} per majority setting). Columns as "
            "in Table 1", hdr, r1_main_rows(S, B, "SensEURCity", keys), widths, size=7)
    d.red_all = False


ABS_RULES = [("MoNIG", "MoNIG"), ("mean", "Mean"), ("median", "Median"), ("huber", "Huber"),
             ("gate_median", "Gate + median"), ("brooks_iyengar", "B–I"), ("DS_agree_val_fine", "Agree. disc."),
             ("DSfix_agree_val_fine", "Agree. disc.†")]


def r1_abs_table(d, B, setting="step_10"):
    rows = []
    for s in SYS:
        for r, n in ABS_RULES:
            v = B["abs"][f"{s}|{setting}|{r}"]
            rows.append([cap(NET[s]) if r == "MoNIG" else "", n, f(v["clean"]), f(v["corrupted"]), f(v["p95"]),
                         f(v["max"]), pct(v["valid"], 1), pct(v["tau"], 1)])
    d.red_all = True
    d.table("Absolute accuracy under a ten-SD step on one source: mean RMSE over cells without and with the fault, mean "
            "95th percentile and largest absolute error, share of valid outputs and share of rows within τ (the median "
            "95 % validation error of the sources) under the fault. Units: °C and µg/m³",
            ["Network", "Rule", "Clean RMSE", "Faulty RMSE", "p95", "Max", "Valid (%)", "Within τ (%)"], rows,
            [2.6, 2.4, 1.7, 1.7, 1.5, 1.7, 1.6, 1.8], size=8)
    d.red_all = False


def r1_fixed_table(d, B, C):
    rows = []
    for r, n in [("gate_median", "Gate + median (reference)")] + FIXED:
        row = [n]
        for s in SYS:
            for setting in ("step_10", "spikes_10"):
                row.append(f(xb(B, s, setting, r)) if r == "gate_median" else t3(pb(B, s, setting, r, "gate_median")))
            row.append(f(B["clean_rmse"][f"{s}|{r}"]))
        rows.append(row)
    d.red_all = True
    d.table("Fixed-mass decomposition (exploratory, corrected frame): mean excess RMSE of gate + median and difference of "
            "each variant from it with 95 % window-bootstrap intervals, for a ten-SD step and ten-SD spikes on one "
            "source, and clean RMSE. BN: building network (°C); SEC: SensEURCity (µg/m³)",
            ["Masses and discount", "BN step", "BN spikes", "BN clean", "SEC step", "SEC spikes", "SEC clean"],
            rows, [4.2, 2.3, 2.3, 1.4, 2.3, 2.3, 1.4], size=7)
    d.red_all = False


KEY_PAIRS = [("MoNIG", "median", "MoNIG − median"), ("median", "gate_median", "Median − gate+med."),
             ("huber", "median", "Huber − median"), ("DS_dempster_fine", "median", "Dempster − median"),
             ("DS_agree_val_fine", "gate_median", "Agree.-disc. − gate+med."),
             ("DS_murphy_fine", "median", "Murphy − median"), ("DS_deng_fine", "median", "Deng − median"),
             ("DSfix_agree_val_fine", "gate_median", "Agree.-disc.† − gate+med.")]


def r1_supp_excess(d, B):
    """Every rule x setting (rows = rules), corrected frame and the pre-registered 256-bin values."""
    rules = R1_RULES + [("DS_dempster_exact", "Dempster, closed form"), ("DS_agree_fine", "Agree. disc. (test $c_k$)"),
                        ("DSfix_agree_fine", "Agree. disc.† (test $c_k$)"), ("DSfix_dempster_fine", "Dempster†"),
                        ("DScw_agree_val_fine", "Agree. disc., common SD"), ("DSstat_fine", "Static reliability†"),
                        ("DS_dempster", "Dempster, 256 bins"), ("DS_agree", "Agree. disc., 256 (test $c_k$)"),
                        ("DS_agree_val", "Agree. disc., 256"), ("DS_murphy", "Murphy, 256"), ("DS_deng", "Deng, 256"),
                        ("DSfix_agree", "Agree. disc.†, 256 (test $c_k$)"), ("DSfix_agree_val", "Agree. disc.†, 256")]
    order = ["step_2", "step_5", "step_10", "spikes_2", "spikes_5", "spikes_10", "drift_2", "drift_5", "drift_10",
             "stuck_0", "maj_step_5", "maj_drift_5"]
    for s in SYS:
        settings = [k for k in order if f"{s}|{k}|MoNIG" in B["excess"]]
        rows = [[n] + [f(B["excess"].get(f"{s}|{k}|{r}")) for k in settings] + [f(B["clean_rmse"].get(f"{s}|{r}"))]
                for r, n in rules]
        hdr = ["Rule"] + [k.replace("maj_", "maj. ").replace("_", " ") for k in settings] + ["Clean RMSE"]
        d.table(f"{cap(NET[s])}: mean excess RMSE ({UNIT[s]}) for every rule and setting, and clean RMSE. Rows marked "
                "256 use the pre-registered 256-bin frame, which is numerically inadequate (main text, Section 4.3); test "
                "$c_k$: agreement scale from out-of-window test rows (offline sensitivity analysis); †fixed-SD masses",
                hdr, rows, [3.6] + [1.0] * (len(settings) + 1), size=6)


def r1_supp_intervals(d, B):
    for s in SYS:
        rows = []
        for setting in ("step_10", "spikes_10", "drift_10", "stuck_0", "maj_step_5", "maj_drift_5"):
            for a, b, n in KEY_PAIRS:
                k = f"{s}|{setting}|{a}-{b}"
                if k not in B["pairs"]:
                    continue
                strata = sorted({x.split("|")[1] for x in B["pairs_stratum"] if x.startswith(s + "|")})
                rows.append([setting if a == "MoNIG" else "", n, t3(B["pairs"][k]),
                             f"[{f(B['pairs_day'][k][1])}, {f(B['pairs_day'][k][2])}]"] +
                            [t3(B["pairs_stratum"][f"{s}|{st}|{setting}|{a}-{b}"]) for st in strata])
        hdr = ["Setting", "Difference", "Window clusters", "Day clusters"] + strata
        d.table(f"{cap(NET[s])}: differences in mean excess RMSE ({UNIT[s]}) with 95 % intervals from window "
                "clusters (all cells), calendar-day clusters, and window clusters within each "
                f"{'target mote' if s == 'Intel' else 'split direction'}", hdr, rows,
                [1.7, 3.0, 2.6, 1.8] + [2.6] * len(strata), size=6)


def r1_supp_weights_gate(d, B):
    rows = []
    for s in SYS:
        for setting in ("step_2", "step_5", "step_10", "spikes_10", "drift_10", "stuck_0", "maj_step_5", "maj_drift_5"):
            w = B["weights"][f"{s}|{setting}"]
            e = B["evidence"][f"{s}|{setting}"]
            g = [B["gate"].get(f"{s}|{setting}|{sg}") for sg in (1, -1)]
            rows.append([cap(NET[s]) if setting == "step_2" else "", setting, t3([100 * x for x in e["share"]], 0),
                         pct(e["share_altered"]), f(w["uniform"], 3), f(w["w_before"], 3), f(w["w_after"], 3),
                         f(w["resid"]), pct(w["share_rose"]), "–" if w["share_worse_given_rose"] is None else
                         pct(w["share_worse_given_rose"]), "–" if w["share_worse_given_fell"] is None else
                         pct(w["share_worse_given_fell"])] + ["–" if x is None else pct(x[0]) for x in g])
    d.table("Evidence, MoNIG weight and gate coverage of the injected source(s) by setting: share of cells with falling "
            "evidence (single source: median log ratio over the window; majority: median over the injected sources of "
            "each source's median log ratio) and on altered rows (median over the cell's altered source-rows); "
            "the remaining columns as in the main text. Share of cells with falling "
            "evidence (window-bootstrap interval) and on altered rows; uniform weight n/K; median normalized MoNIG weight "
            "before and after injection; median absolute residual; share of cells where the weight rose; share where "
            "MoNIG's excess exceeded the mean's given that the weight rose or fell; gate rejection of injected rows for "
            "positive and negative faults (%)",
            ["Network", "Setting", "ν down (%)", "Altered rows (%)", "n/K", "w before", "w after", "|resid.|",
             "w rose (%)", "Worse | rose (%)", "Worse | fell (%)", "Gate + (%)", "Gate − (%)"], rows,
            [1.9, 1.6, 2.0, 1.2, 0.9, 1.0, 1.0, 1.0, 1.0, 1.2, 1.2, 1.0, 1.0], size=6)
    rows = [[cap(NET[s]), pct(B["gate"][f"{s}|clean"]["reject_any"], 1), pct(B["gate"][f"{s}|clean"]["reject_src"], 2),
             f"{f(B['gate'][f'{s}|thr']['median'], 1)} [{f(B['gate'][f'{s}|thr']['q25'], 1)}, "
             f"{f(B['gate'][f'{s}|thr']['q75'], 1)}]"] for s in SYS]
    d.table("Gate on uninjected rows: share of rows with at least one source rejected, share of source readings "
            "rejected, and gate threshold (validation maximum |z|, 99.9 % quantile; median and quartiles over runs and "
            "sources)", ["Network", "Rows (%)", "Readings (%)", "Threshold"], rows, [3.5, 2.5, 2.5, 4.0], size=8)


SUPP_ABS_RULES = ABS_RULES[:6] + [("DS_dempster_fine", "Dempster"), ("DS_murphy_fine", "Murphy"),
                                   ("DS_deng_fine", "Deng")] + ABS_RULES[6:]


def r1_supp_abs(d, B):
    rows = []
    for s in SYS:
        for setting in ("step_10", "spikes_10", "drift_10", "stuck_0", "maj_step_5", "maj_drift_5"):
            for r, n in SUPP_ABS_RULES:
                v = B["abs"][f"{s}|{setting}|{r}"]
                rows.append([cap(NET[s]) if setting == "step_10" and r == "MoNIG" else "",
                             setting if r == "MoNIG" else "", n, f(v["corrupted"]), f(v["p95"]), f(v["max"]),
                             pct(v["valid"], 1), pct(v["tau"], 1), f(v["run"], 1)])
    d.table("Absolute accuracy of every rule (belief-function rules on the corrected frame) under six fault settings (single-source faults with m = 10, stuck values, five-SD majority faults): mean faulty RMSE, mean 95th percentile and largest "
            "absolute error, valid outputs, rows within τ, and mean longest run of consecutive rows with error above τ (not of invalid outputs)",
            ["Network", "Setting", "Rule", "Faulty RMSE", "p95", "Max", "Valid (%)", "Within τ (%)", "Longest run"],
            rows, [2.2, 1.8, 2.2, 1.6, 1.4, 1.5, 1.4, 1.6, 1.5], size=6)


def r1_supp_grid(d, G, B, worst):
    rows = [[k.replace("|", ", "), v["cells"], f(v["rmse_256"]),
             f(v["rmse_4096"]), f(v["rmse_256r"]), f(v["rmse_4096r"]), f(v["rmse_pw"]), f(v["rmse_median"]),
             pct(v["share_cells_rel_le_5pct"]), pct(v["share_rows_dev_pw_le"]), pct(v["share_rows_maxmass_gt_0999"], 1),
             v["agree_singleton_zero_rows"]] for k, v in G.items()]
    d.table("Discretization diagnostics of the pre-registered frame (Dempster's rule on self-reported-variance masses): "
            "total (not excess) RMSE by number of bins and with a recentred frame, closed form, median; share of cells within 5 % of the "
            "4,096-bin RMSE; rows within tolerance of the closed form; rows whose largest bin holds more than 0.999 of "
            "the mass; rows where the discounted singleton mass vanished (fallback to the median)",
            ["System, rows", "Cells", "256", "4,096", "256 rec.", "4,096 rec.", "Closed", "Median",
             "≤ 5 % (%)", "≤ tol. (%)", "Max bin (%)", "Fallback"], rows,
            [2.6, 0.9, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2], size=6)
    rows = [[c["system"], c["run"], c["win"], c["setting"], c["units"] or "–", f(c["s_max"]), f(c["rmse_256"]),
             f(c["rmse_4096"]), f(c["rmse_pw"]), f(c["rmse_median"])] for c in worst]
    d.table("The ten cells with the largest 256-bin error relative to the closed form: largest self-reported "
            "predictive SD in the window and RMSE of Dempster's rule with 256 and 4,096 bins, of the closed form and of "
            "the median", ["System", "Run", "Window", "Setting", "Injected", "Largest SD", "256", "4,096", "Closed",
                           "Median"], rows, [1.7, 1.8, 1.8, 1.6, 1.2, 1.6, 1.4, 1.4, 1.4, 1.4], size=6)
    v = B.get("fine_validation", {})
    if v:
        d.para("Validation of the corrected frame (Amendment 5). " + " ".join(
            f"{cap(NET[s])}: 99th percentile of |Dempster − closed form| over rows at most "
            f"{f(x['p99_max_over_files'], 4)} (tolerance {f(x['tol'], 3)}; largest deviation {f(x['max_dev'], 3)}); "
            f"share of the {x['n_checked_cells']} re-checked cells whose RMSE changed by at most 5 % with a four-times "
            "finer frame: " + ", ".join(f"{VNAME.get(k, k)} {pct(c)} %" for k, c in x["conv"].items()) +
            f"; largest number of bins {x['nb_max']:,}, rows at the cap {x['n_capped']}." for s, x in v.items()))


def r1_supp_secondary(d, SEC, clean=None):
    names = [("MoNIG_full", "MoNIG, published objective"), ("RBA_clean", "RELIABLE-BA clean"),
             ("RBA_all", "RELIABLE-BA all"), ("RBA_trainrows", "RELIABLE-BA train rows"), ("median", "Median")]
    rows = []
    for setting in ("step_2", "step_5", "step_10", "spikes_10", "drift_10", "stuck_0", "maj_step_5", "maj_drift_5"):
        if setting not in SEC["excess"]:
            continue
        rows.append([setting, SEC["n_cells"][setting], f(SEC["excess"][setting]["MoNIG"])] +
                    [t3(SEC["pairs"][f"{setting}|{a}-MoNIG"]) for a, _ in names])
    d.red_all = True
    d.table("SensEURCity, seed 0 of each direction (the only checkpoints with end-to-end models): excess RMSE (µg/m³) "
            "of post hoc MoNIG and paired difference of each learned fusion and of the median from it on matched "
            "splits, windows and cells, each method with its own saved model, with 95 % window-bootstrap intervals"
            + (f"; clean RMSE {f(clean['MoNIG'])} for post hoc MoNIG and {f(clean['MoNIG_full'])} for MoNIG with the "
               "published objective" if clean else ""),
            ["Setting", "Cells", "MoNIG post hoc"] + [n for _, n in names], rows, [1.8, 1.0, 1.6] + [2.6] * 5, size=6)
    d.red_all = False


RNAME = {"DS_agree_fine": "agreement discounting (test-row scale)", "DS_agree_val_fine": "agreement discounting",
         "DSfix_agree_fine": "fixed-SD agreement discounting (test-row scale)",
         "DSfix_agree_val_fine": "fixed-SD agreement discounting", "DScw_agree_val_fine": "common-SD agreement discounting",
         "DSstat_fine": "static-reliability discounting", "DS_dempster_fine": "Dempster's rule", "DS_murphy_fine": "Murphy's rule",
         "DS_deng_fine": "Deng et al.'s rule", "DSfix_dempster_fine": "fixed-SD Dempster", "DSfix_murphy_fine": "fixed-SD Murphy",
         "DSfix_deng_fine": "fixed-SD Deng"}


VNAME = {**RNAME, "DS_agree_val_fine": "agreement discounting (validation scale)",
         "DSfix_agree_val_fine": "fixed-SD agreement discounting (validation scale)",
         "DScw_agree_val_fine": "common-SD agreement discounting (validation scale)"}


def r1_verdict_rows(S, V, B):
    rows = verdict_rows(S, V)
    for r in rows:
        if r[0].startswith("H1"):
            r[1:] = [r[1 + j] + f" ⟦[upper bounds {', '.join(pct(B['H1'][f'{sy}|{k}']['share'][2]) + ' %' for k in ('step_5', 'step_10'))}]⟧"
                     for j, sy in enumerate(SYS)]
        if r[0].startswith("H4a") or r[0].startswith("H4b"):
            r[0] += " ⟦(256-bin, failed implementation)⟧"
    a = ["⟦H4a re-evaluated on the corrected frame⟧"] + [
        f"⟦{'Supported' if B['H4a'][f'{sy}|DS_dempster_fine']['supported'] else 'Not supported'} "
        f"({t3(B['H4a'][f'{sy}|DS_dempster_fine']['diff'])})⟧" for sy in SYS]
    b = ["⟦H4b re-evaluated (corrected frame, validation $c_k$)⟧"] + [
        f"⟦{'Supported' if B['H4b'][f'{sy}|DS_agree_val_fine']['supported'] else 'Not supported'} "
        f"({t3(B['H4b'][f'{sy}|DS_agree_val_fine']['diff'])}; bound {f(B['H4b'][f'{sy}|DS_agree_val_fine']['bound'])})⟧"
        for sy in SYS]
    k = [j for j, r in enumerate(rows) if r[0].startswith("H4b")][0]
    return rows[:k + 1] + [a, b] + rows[k + 1:]


class MD:
    """Collects tables as Markdown, numbered as in the article."""
    def __init__(self):
        self.out, self.prefix, self.n, self.red_all = [], "", 0, False

    @staticmethod
    def clean(x):
        x = re.sub("[\u27e6\u27e7$]", "", str(x)).replace("Demp-ster", "Dempster")
        return x.replace("|", "\\|").replace("c_k", "c_k")

    def table(self, caption, header, rows, widths=None, size=9):
        self.n += 1
        self.out += [f"**Table {self.prefix}{self.n}.** {self.clean(caption)}", "",
                     "| " + " | ".join(map(self.clean, header)) + " |", "|" + "---|" * len(header)]
        self.out += ["| " + " | ".join(map(self.clean, r)) + " |" for r in rows] + [""]

    def para(self, t):
        self.out += [self.clean(t), ""]


def main():
    def rd(p):
        return json.loads((E48 / p).read_text())
    global _B
    SUM, B, C, GJ, SEC = (rd(p) for p in ("summary48.json", "48b/summary48b.json", "48c/summary48c.json",
                                          "48b/grid48.json", "48b/secondary48.json"))
    _B, S, V = B, SUM["summary"], SUM["verdicts"]
    cells = [c for v in GJ["cells"].values() for c in v] if isinstance(GJ["cells"], dict) else GJ["cells"]
    worst = sorted(cells, key=lambda c: -(c["rmse_256"] - c["rmse_pw"]))[:10]
    d = MD()
    d.out += ["# Tables of the article", ""]
    r1_main_tables(d, S, B)
    r1_abs_table(d, B)
    r1_fixed_table(d, B, C)
    d.table("Pre-registered hypotheses and verdicts (step and spikes: single source; majority: common mode)",
            ["Hypothesis", "Building network", "SensEURCity"], r1_verdict_rows(S, V, B))
    d.out += ["# Tables of the supplementary material", ""]
    d.prefix, d.n = "S", 0
    r1_supp_excess(d, B)
    r1_supp_intervals(d, B)
    r1_supp_weights_gate(d, B)
    r1_supp_abs(d, B)
    r1_supp_grid(d, GJ["summary"], B, worst)
    r1_supp_secondary(d, SEC, S["SensEURCity_secondary"]["uninjected_rmse"])
    (E48 / "TABLES.md").write_text("\n".join(d.out), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
