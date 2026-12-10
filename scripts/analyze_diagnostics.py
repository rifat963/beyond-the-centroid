"""Exploratory diagnostics from training logs (PREREG Amendment 3, item 8). CPU only, no new runs.
For each finished run: gradient cosine between the latent loss and the NTP loss on trunk parameters (logged every
500 steps), averaged over early (< 30% of training) and late (>= 70%) steps; for A3, the mixture-weight entropy
(max = log K) and the effective number of components exp(entropy of the mean usage).
Usage: python scripts/analyze_diagnostics.py [glob, default 'lamsweep_*']
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

pattern = sys.argv[1] if len(sys.argv) > 1 else "lamsweep_*"
print(f"{'run':34} {'cos early':>9} {'cos late':>9} {'cos all':>8} {'mixH/logK':>9} {'eff comps':>9}")
for d in sorted(Path("runs").glob(pattern)):
    if not (d / "DONE").exists():
        continue
    c = yaml.safe_load(open(d / "config.yaml"))
    if c["arm"] in ("A0", "A0s"):
        continue
    rows = [json.loads(l) for l in open(d / "log.jsonl") if '"grad_cos"' in l]
    total = c.get("total_steps") or max(r["step"] for r in rows)
    cos = np.array([(r["step"], r["grad_cos"]) for r in rows if r["step"] > 1])
    early = cos[cos[:, 0] < 0.3 * total, 1].mean()
    late = cos[cos[:, 0] >= 0.7 * total, 1].mean()
    mix = ""
    m = [r for r in rows if "mix_entropy" in r]
    if m:
        last = m[-1]
        u = np.array(last["mix_usage"]); u = u / u.sum()
        mix = f"{last['mix_entropy'] / math.log(len(u)):9.2f} {math.exp(-(u * np.log(u + 1e-12)).sum()):9.2f}"
    name = f"{c['arm']}{'K' + str(c['K']) if c['arm'] == 'A3' else ''} lam={c['lam']} seed={c['seed']}"
    print(f"{name:34} {early:9.3f} {late:9.3f} {cos[:, 1].mean():8.3f} {mix}")
