"""H2 table (3,000-step short-budget grid): mean and 95% CI per (k, arm, K, b), plus the registered H2 test.

Reads runs/h2-* and, for A1 at k = 1, runs/gate2-* at the same mu (seeds 0-2). Groups by k and K, which
table_gate2.py does not do (it mixes k = 1 and k = 2 runs).
"""
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import yaml

MU = 0.01
T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}
runs = Path(__file__).resolve().parent.parent / "runs"
groups = defaultdict(dict)  # (k, arm, K, b) -> {seed: final}
for d in sorted(list(runs.glob("h2-*")) + list(runs.glob("gate2-*"))):
    if not (d / "DONE").exists():
        continue
    c = yaml.safe_load((d / "config.yaml").read_text())
    if c["mu"] != MU or (d.name.startswith("gate2") and c["arm"] != "A1"):
        continue
    K = c.get("K") if c["arm"] == "A3" else "-"
    groups[(c.get("k", 1), c["arm"], K, c["b"])][c["seed"]] = json.loads((d / "final.json").read_text())


def ci(v):
    return T975[len(v)] * st.stdev(v) / len(v) ** 0.5 if len(v) > 1 else float("nan")


print(f"{'k':>2} {'arm':4} {'K':>2} {'b':>2} {'n':>2}  {'recovery (r=1/4)':18} {'r=1/8':>6} {'r=3/8':>6}"
      f"  {'centroid':>8} {'nearest':>8} {'spread':>7} {'energy':>7}")
for (k, arm, K, b), rs in sorted(groups.items(), key=lambda x: str(x[0])):
    v = list(rs.values())
    rec = [r["recovery"] for r in v]
    m = lambda key: st.mean(r[key] for r in v)
    print(f"{k:>2} {arm:4} {K!s:>2} {b:>2} {len(v):>2}  {st.mean(rec):.3f} +- {ci(rec):.3f}     "
          f"{m('recovery_r0.125'):6.3f} {m('recovery_r0.375'):6.3f}  {m('centroid_distance'):8.3f} "
          f"{m('nearest_mode_distance'):8.3f} {m('mode_spread'):7.3f} {m('energy_score'):7.3f}")

# Registered H2 test (PREREG.md): k = 1, b = 8.
ceiling = 1 - (1 - 1 / 8) ** 64
print(f"\nRegistered H2 test, k = 1, b = 8: need recovery >= {0.9 * ceiling:.3f} and >= A2 + 0.20 (paired, CI > 0)")
a2 = groups[(1, "A2", "-", 8)]
for arm, K in [("A3", 8), ("A4", "-"), ("A3", 4)]:
    g = groups[(1, arm, K, 8)]
    seeds = sorted(set(g) & set(a2))
    diff = [g[s]["recovery"] - a2[s]["recovery"] for s in seeds]
    rec = [g[s]["recovery"] for s in seeds]
    lo = st.mean(diff) - ci(diff)
    ok = st.mean(rec) >= 0.9 * ceiling and st.mean(diff) >= 0.20 and lo > 0
    print(f"  {arm} K={K}: recovery {st.mean(rec):.3f}, minus A2 {st.mean(diff):+.3f} "
          f"(CI low {lo:+.3f}), n={len(seeds)} -> {'PASS' if ok else 'FAIL'}")
