"""Amendment 4.13: replication manifest for exp. 48 / 48b / 48c (no new results).
python manifest48.py  ->  results/manifest/manifest48.json, results/manifest/cells_48{b,c}.csv.gz, base_48{b,c}.csv.gz
Windows are recomputed with the run scripts' own code and seeds and checked against the stored window indices."""
import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common48 import E46, E47, MAIN, choose_windows

HERE = Path(__file__).resolve().parent
OUTM = HERE / "results" / "manifest"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def iso(minutes):
    """SensEURCity time stamps are minutes since 1970-01-01 UTC."""
    return pd.Timestamp(int(minutes) * 60, unit="s", tz="UTC").isoformat()


def s8_windows():
    sys.path.insert(0, str(E47))
    import inject as I47
    L, W = 120, 16
    out = {}
    for direction in ("D1", "D2"):
        r0 = np.load(E46 / f"results/rows/s8_{direction}_seed0.npz", allow_pickle=True)
        tt, F = r0["t"], r0["F"]
        old, _ = I47.windows(tt, F, direction)
        clean = F.sum(1) == 0
        cs = np.r_[0, np.cumsum(~clean)]
        ok = (cs[L:] - cs[:-L]) == 0
        big = np.r_[0, np.cumsum(np.diff(tt) > 2)]
        ok &= (big[L - 1:] - big[:len(tt) - L + 1]) == 0
        sb = 4800 if direction == "D1" else 4900
        wb, _ = choose_windows(ok, L, W, np.random.default_rng(sb), exclude=old)
        sc = 5800 if direction == "D1" else 5900
        wc, _ = choose_windows(ok, L, W, np.random.default_rng(sc), exclude=list(old) + list(wb))
        for mode, wins, sw in (("b", wb, sb), ("c", wc, sc)):
            stored = json.loads((HERE / "results" / f"48{mode}" / f"s8_{direction}_seed0.json").read_text())["info"]["windows"]
            assert wins == stored, (direction, mode)
            out[f"{mode}|{direction}"] = dict(
                window_seed=sw, sign_spike_seed=sw + 1, majority_seed=sw + 2, excluded_exp47_windows=[int(x) for x in old],
                windows=[dict(win=f"{direction}_w{w}", start_index=int(s0), t_start_utc=iso(tt[s0]), t_end_utc=iso(tt[s0 + L - 1]))
                         for w, s0 in enumerate(wins)])
    return out


def checkpoints():
    out = {}
    for direction in ("D1", "D2"):
        for s in (0, 1, 2):
            p = E47 / f"results/models/s8_{direction}_seed{s}.pt"
            out[f"SensEURCity|{direction}_s{s}"] = dict(path=str(p.relative_to(MAIN)).replace("\\", "/"), sha256=sha(p))
    out["Intel"] = ("retrained in every run by intel48b.py with the original code and seeds of the earlier study "
                    "(exp. 20/47); test outputs reproduced exactly (reproduction_maxabs in each run record)")
    return out


def cells_tables(mode):
    folder = HERE / "results" / f"48{mode}"
    cells, base = [], []
    for f in sorted(folder.glob("*.json")):
        if not (f.name.startswith("intel_") or f.name.startswith("s8_")):
            continue
        J = json.loads(f.read_text())
        fine_p = folder / f"fine_{f.stem}.json"
        Fz = json.loads(fine_p.read_text())["cells"] if fine_p.exists() else {}
        system = "Intel" if f.name.startswith("intel") else "SensEURCity"
        for b in J["base"]:
            r = dict(system=system, run=b["run"], win=b["win"], **{f"rmse_{k}": v for k, v in b["rmse"].items()},
                     clean_reject_any=b["clean_reject_any"])
            for k, v in Fz.get(f"{b['run']}|{b['win']}|base", {}).items():
                r[f"rmse_{k}"] = v["rmse"]
            base.append(r)
        for c in J["cells"]:
            key = f"{c['run']}|{c['win']}|{c['type']}|{c['m']}|{'-'.join(map(str, c['units']))}"
            r = dict(system=system, run=c["run"], win=c["win"], type=c["type"], m=c["m"],
                     units="-".join(map(str, c["units"])), sign=c["sign"], lognu_med=c["lognu_med"],
                     w_before=c["w_before"], w_after=c["w_after"], gate_rate=c["gate_rate"],
                     **{f"rmse_{k}": v for k, v in c["rmse"].items()})
            for k, v in Fz.get(key, {}).items():
                r[f"rmse_{k}"] = v["rmse"]
            cells.append(r)
    for name, rows in (("cells", cells), ("base", base)):
        with gzip.open(OUTM / f"{name}_48{mode}.csv.gz", "wt", newline="") as fh:
            pd.DataFrame(rows).to_csv(fh, index=False)
    runs = {}
    for f in sorted(folder.glob("*.json")):
        if f.name.startswith("intel_") or f.name.startswith("s8_"):
            info = json.loads(f.read_text())["info"]
            for r in info["runs"]:
                runs[r["run"]] = {k: r[k] for k in r}
            if f.name.startswith("intel_"):
                for r in info["runs"]:
                    runs[r["run"]]["windows_note"] = "indices into the clean test subsequence of the run's origin"
    return len(cells), len(base), runs


def main():
    OUTM.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    man = {"code_commit": commit,
           "earlier_release": "10.5281/zenodo.23903050 (data preparation, exp. 20/42/46/47, saved SensEURCity models)",
           "design": {"PREREGISTRO_v11.md": "pre-registration (H1-H5, analysis plan)",
                      "README.md": "amendments 1-5 and addendum 4.12-4.13, each dated and committed before its computation"},
           "tables": {"Tables 1-2 (excess RMSE)": "48b + fine (amendment 5); non-belief-function rules identical to exp. 48",
                      "Table 3 (absolute accuracy)": "48b, amendment 4.6",
                      "Table 4 (discretization)": "grid48.py, amendment 4.3",
                      "Table 5 (fixed-mass decomposition)": "48b + fine, amendment 4.8",
                      "Table 6 (hypotheses)": "exp. 48 (pre-registered) + 48b/fine (re-evaluated)",
                      "Confirmation": "48c, amendment 4.9 (verdict on bf.py 256-bin), corrected frame alongside"},
           "senseurcity_windows": s8_windows(), "checkpoints": checkpoints(), "runs": {}}
    for mode in ("b", "c"):
        n, nb, runs = cells_tables(mode)
        man["runs"][f"48{mode}"] = runs
        man[f"n_cells_48{mode}"], man[f"n_base_48{mode}"] = n, nb
    (OUTM / "manifest48.json").write_text(json.dumps(man, indent=1, default=str))
    print("manifest:", {k: man[k] for k in man if k.startswith("n_")})


if __name__ == "__main__":
    main()
