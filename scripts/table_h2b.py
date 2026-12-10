"""H2b table and registered test (PREREG.md, section H2b). Reads runs/h2b-*. Final-step values only."""
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import yaml

T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}
runs = Path(__file__).resolve().parent.parent / "runs"
g = defaultdict(dict)
for d in sorted(runs.glob("h2b-*")):
    if (d / "DONE").exists():
        c = yaml.safe_load((d / "config.yaml").read_text())
        g[(c["arm"], c["b"])][c["seed"]] = json.loads((d / "final.json").read_text())
ci = lambda v: T975[len(v)] * st.stdev(v) / len(v) ** 0.5 if len(v) > 1 else float("nan")

print(f"{'arm':4} {'b':>2} {'n':>2}  {'recovery':16} {'r=1/8':>6} {'r=3/8':>6} {'centroid':>8} {'energy':>7}  per seed")
for (arm, b), rs in sorted(g.items()):
    v = [rs[s]["recovery"] for s in sorted(rs)]
    m = lambda k: st.mean(r[k] for r in rs.values())
    print(f"{arm:4} {b:>2} {len(v):>2}  {st.mean(v):.3f} +- {ci(v):.3f}   {m('recovery_r0.125'):6.3f} "
          f"{m('recovery_r0.375'):6.3f} {m('centroid_distance'):8.3f} {m('energy_score'):7.3f}  {[round(x, 3) for x in v]}")

ceiling = 1 - (1 - 1 / 8) ** 64
need = 0.9 * ceiling
print("\nControl (b = 1, seed 0, must be >= 0.9): "
      + ", ".join(f"{a} {g[(a, 1)][0]['recovery']:.3f}" for a in ("A3", "A4") if 0 in g[(a, 1)]))
print(f"Registered H2b test, b = 8: recovery >= {need:.3f} and >= A2 + 0.20, paired 95% CI of difference > 0")
a2 = g[("A2", 8)]
verdicts = {}
for arm in ("A3", "A4"):
    rs = g[(arm, 8)]
    seeds = sorted(set(rs) & set(a2))
    rec = [rs[s]["recovery"] for s in seeds]
    diff = [rs[s]["recovery"] - a2[s]["recovery"] for s in seeds]
    lo = st.mean(diff) - ci(diff)
    ok = len(seeds) == 5 and st.mean(rec) >= need and st.mean(diff) >= 0.20 and lo > 0
    verdicts[arm] = ok
    print(f"  {arm}: mean recovery {st.mean(rec):.3f} (CI +-{ci(rec):.3f}), minus A2 {st.mean(diff):+.3f} "
          f"(CI low {lo:+.3f}), n = {len(seeds)} -> {'PASS' if ok else 'FAIL'}")
print("H2b supported" if any(verdicts.values()) else "H2b not supported",
      "| passing arms:", [a for a, ok in verdicts.items() if ok])
