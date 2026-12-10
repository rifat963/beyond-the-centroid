"""k = 2 summary: short check (h2-b*-k2, 3,000 steps) and long runs (k2long, 30,000 steps); mean and 95% CI over seeds."""
import json
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

root = Path(__file__).resolve().parents[1]
cells = {}
for pat, tag in (("h2-b*-k2_S_*", "short"), ("k2long-b*-k2_S_*", "long")):
    for d in sorted((root / "runs").glob(pat)):
        if not (d / "DONE").exists():
            continue
        c = yaml.safe_load((d / "config.yaml").read_text())
        f = json.loads((d / "final.json").read_text())
        arm = c["arm"] + (f"K{c['K']}" if c["arm"] == "A3" else "")
        cells.setdefault((tag, arm, c["b"]), []).append((c["seed"], f))

out = {}
for key, runs in sorted(cells.items()):
    seeds = sorted(s for s, _ in runs)
    assert seeds == [0, 1, 2], (key, seeds)
    row = {}
    for m in ("recovery_r0.125", "recovery_r0.25", "recovery_r0.375", "centroid_distance", "energy_score", "val_ntp"):
        x = np.array([f[m] for _, f in runs])
        row[m] = (x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    row["ceiling"] = runs[0][1]["recovery_ceiling"]
    out["|".join(map(str, key))] = {k: v for k, v in row.items()}
    print(key, " ".join(f"{m}={v[0]:.4f}+-{v[1]:.4f}" if isinstance(v, tuple) else f"{m}={v:.3f}"
                        for m, v in row.items()))
(root / "paper/figures/data/k2.json").write_text(json.dumps(out, indent=1))
