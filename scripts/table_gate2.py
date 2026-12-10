"""Gate 2 table: mean and 95% CI (t, n seeds) per arm and b, from runs/gate2*.  Optional arg: phase prefix."""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import yaml

prefix = sys.argv[1] if len(sys.argv) > 1 else "gate2-"
T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}
groups = defaultdict(list)
for d in sorted((Path(__file__).resolve().parent.parent / "runs").glob(prefix + "*")):
    if (d / "DONE").exists():
        c = yaml.safe_load((d / "config.yaml").read_text())
        groups[(c["arm"], c["b"], c["mu"])].append(json.loads((d / "final.json").read_text()))
keys = ["val_ntp", "recovery_r0.125", "recovery", "recovery_r0.375", "centroid_distance",
        "nearest_mode_distance", "mode_spread", "radius", "energy_score", "target_rank", "hidden_rank"]
for (arm, b, mu), rs in sorted(groups.items()):
    print(f"{arm} b={b} mu={mu} n={len(rs)}")
    for k in keys:
        v = [r[k] for r in rs if k in r]
        if v:
            m = st.mean(v)
            ci = T975[len(v)] * st.stdev(v) / len(v) ** 0.5 if len(v) > 1 else float("nan")
            print(f"   {k:22s} {m:8.4f} +- {ci:.4f}   {[round(x, 3) for x in v]}")
