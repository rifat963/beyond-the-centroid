"""Divergence analysis of the S-grid text runs (seeds 1-6), from the training logs only (no GPU).
For every finished sgrid run: which rule fired (grad norm > 3 after step 100, final val > min val + 0.05), the first
step with grad norm > 3, the step of the lowest validation loss, the val loss rise at the end, and the SIGReg value.
Writes paper/figures/data/divergence.json and prints a table. Run inside Ubuntu from the project root:
  PYTHONPATH=. python scripts/analyze_divergence.py
"""
import json
from pathlib import Path

import yaml

from scripts.run_s_grid import diverged

rows = []
for d in sorted(Path("runs").glob("sgrid_S_*")):
    if not (d / "DONE").exists():
        continue
    c = yaml.safe_load((d / "config.yaml").read_text())
    log = [json.loads(line) for line in open(d / "log.jsonl")]
    train = [r for r in log if "grad_norm" in r]
    vals = [(r["step"], r["val_ntp"]) for r in log if r.get("event") in ("eval", "final")]
    total = next(r["total"] for r in log if r.get("event") == "start")
    spike = next((r["step"] for r in train if r["step"] > 100 and r["grad_norm"] > 3), None)
    vmin_step, vmin = min(vals, key=lambda x: x[1])
    arm = c["arm"] + (f"K{c['K']}" if c["arm"] == "A3" else "")
    rows.append(dict(run=d.name, arm=arm, seed=c["seed"], diverged=bool(diverged(d)), total=total,
                     first_spike=spike, spike_frac=None if spike is None else round(spike / total, 3),
                     max_grad=round(max(r["grad_norm"] for r in train if r["step"] > 100), 2),
                     val_min=round(vmin, 4), val_min_step=vmin_step, val_final=round(vals[-1][1], 4),
                     val_rise=round(vals[-1][1] - vmin, 4),
                     rule="grad" if spike is not None else ("val" if vals[-1][1] > vmin + 0.05 else "-")))
order = ["A0", "A0s", "A1", "A2", "A3K8", "A4"]
rows.sort(key=lambda r: (order.index(r["arm"]) if r["arm"] in order else 99, r["seed"]))
print(f"{'arm':6s} seed div  rule first_spike (frac) max_grad val_min@step  val_final rise")
for r in rows:
    print(f"{r['arm']:6s} {r['seed']:4d} {'Y' if r['diverged'] else '-':3s}  {r['rule']:4s} "
          f"{str(r['first_spike']):>6s} ({str(r['spike_frac']):>5s}) {r['max_grad']:8.2f} "
          f"{r['val_min']:.4f}@{r['val_min_step']:<6d} {r['val_final']:.4f} {r['val_rise']:+.4f}")
out = Path("paper/figures/data")
out.mkdir(parents=True, exist_ok=True)
(out / "divergence.json").write_text(json.dumps(rows, indent=1))
