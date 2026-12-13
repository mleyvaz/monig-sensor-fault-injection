"""Amendment 4.1 reproduction gate: every per-cell RMSE/MedAE of every exp. 48 rule must match (< 1e-9)."""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parent / "results"
worst, n = 0.0, 0
for f in sorted([p for p in (R / "48b").glob("*.json") if p.name.startswith(("intel_", "s8_"))]):
    a, b = json.loads((R / f.name).read_text()), json.loads(f.read_text())
    for part in ("base", "cells"):
        assert len(a[part]) == len(b[part]), (f.name, part)
        for x, y in zip(a[part], b[part]):
            assert (x["run"], x["win"]) == (y["run"], y["win"])
            if part == "cells":
                assert (x["type"], x["m"], x["units"]) == (y["type"], y["m"], y["units"])
            for met in ("rmse", "medae"):
                for k, v in x[met].items():
                    worst = max(worst, abs(v - y[met][k])); n += 1
    print(f.name, "ok so far, max abs diff", worst)
print("compared", n, "values; max abs diff", worst, "PASS" if worst < 1e-9 else "FAIL")
sys.exit(0 if worst < 1e-9 else 1)
