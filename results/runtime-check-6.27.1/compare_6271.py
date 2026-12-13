"""Compare every output column of the published runner under policyengine.py
6.2.5 (October, core-diff/r625/out) and 6.27.1 (r6271/out) on the same subset."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
old, new, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
report = {}
for scenario in ("baseline", "ten_twenty", "no_limit"):
    for name in ("persons", "households", "persons_diagnostics"):
        a = pd.read_csv(old / scenario / f"{name}.csv.gz")
        b = pd.read_csv(new / scenario / f"{name}.csv.gz")
        same = a.shape == b.shape and list(a.columns) == list(b.columns)
        diffs = {}
        if same:
            for c in a.columns:
                x, y = a[c].to_numpy(), b[c].to_numpy()
                if x.dtype.kind in "fcib" and y.dtype.kind in "fcib":
                    xf, yf = x.astype(float), y.astype(float)
                    if not np.array_equal(xf, yf, equal_nan=True):
                        d = np.abs(xf - yf)
                        diffs[c] = {"rows": int((d > 0).sum()), "max_abs": float(np.nanmax(d))}
                elif not (a[c] == b[c]).all():
                    diffs[c] = "non-numeric"
        report[f"{scenario}/{name}"] = {"rows": len(a), "same_shape": same, "differing_columns": diffs}
out.write_text(json.dumps(report, indent=1))
for k, v in report.items():
    print(k, v["rows"], v["same_shape"], v["differing_columns"] or "IDENTICAL")
