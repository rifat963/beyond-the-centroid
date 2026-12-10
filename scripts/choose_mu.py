"""Apply the mu rule fixed on 2026-11-25: the largest mu whose validation NTP is within 1% of the best
mu tested. Usage: python scripts/choose_mu.py synthetic|bin   (reads runs/musweep*, prints the mu)
"""
import json
import sys
from pathlib import Path

import yaml

data = sys.argv[1]
results = {}
for d in (Path(__file__).resolve().parent.parent / "runs").glob("musweep*"):
    c = yaml.safe_load((d / "config.yaml").read_text())
    if c["data"] == data and (d / "DONE").exists():
        results[c["mu"]] = json.loads((d / "final.json").read_text())["val_ntp"]
best = min(results.values())
ok = [mu for mu, v in results.items() if v <= 1.01 * best]
print(f"{len(results)} values of mu, best val NTP {best:.4f}", file=sys.stderr)
for mu, v in sorted(results.items()):
    print(f"  mu={mu:<8g} {v:.4f}  {'within 1%' if mu in ok else ''}", file=sys.stderr)
print(max(ok))
