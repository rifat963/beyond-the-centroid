"""Gate 3 table: lambda sweep on S, seed 0, selection by val NTP (CLAUDE.md fair tuning).
Reads the 'final' event of every finished lamsweep_* run. Usage: python scripts/table_lambda.py"""
import json
from pathlib import Path

import yaml

rows = []
for d in sorted(Path("runs").glob("lamsweep_*")):
    if not (d / "log.jsonl").exists():
        continue
    final = [json.loads(l) for l in open(d / "log.jsonl") if '"final"' in l]
    if not final:
        continue                                   # crashed or unfinished run
    c = yaml.safe_load(open(d / "config.yaml"))
    arm = c["arm"] + (f"K{c['K']}" if c["arm"] == "A3" else "")
    rows.append((arm, float(c["lam"]), final[-1]["val_ntp"], final[-1]["val_perplexity"],
                 final[-1]["hidden_rank"], d.name))

ref = {a: v for a, _, v, *_ in rows if a in ("A0", "A0s")}
print(f"{'arm':6} {'lambda':>6} {'val_ntp':>8} {'ppl':>7} {'rank':>6} {'-A0s':>8}  best")
best = {}
for a, lam, v, *_ in rows:
    if a not in ref and (a not in best or v < best[a][1]):
        best[a] = (lam, v)
for a, lam, v, ppl, rk, name in sorted(rows, key=lambda r: (r[0], r[1])):
    diff = v - ref["A0s"] if "A0s" in ref else float("nan")
    mark = "  <-" if a in best and best[a][0] == lam else ""
    print(f"{a:6} {lam:6.2f} {v:8.4f} {ppl:7.2f} {rk:6.1f} {diff:+8.4f}{mark}")
print(f"\n{len(rows)} finished runs")
