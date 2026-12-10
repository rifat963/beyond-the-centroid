"""Live progress of the runs in runs/. Read-only; Ctrl+C stops watching, not the training.
  wsl -d Ubuntu -- ~/envs/btc/bin/python "<this file>" gate1
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "runs"
pattern = sys.argv[1] if len(sys.argv) > 1 else ""


def summary(d):
    start, last, final, config = {}, {}, {}, (d / "config.yaml").read_text()
    log = d / "log.jsonl"
    for line in log.read_text().splitlines() if log.exists() else []:
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue  # line still being written
        if r.get("event") == "start":
            start = r
        elif r.get("event") == "final":
            final = r
        elif "tokens_per_s" in r and "event" not in r:
            last = r
    get = lambda k: int(next((x.split(":")[1] for x in config.splitlines() if x.startswith(k + ":")), "0"))
    total, step = start.get("total", 0), last.get("step", 0)
    arm = f"{d.name.split('_')[0]:30s} {d.name.split('_')[2]}"
    if final:
        return f"{arm:6s} DONE      val loss {final['val_ntp']:.4f}   peak {final.get('peak_vram_gib', 0):.1f} GiB"
    if not last:
        return f"{arm:6s} starting (compiling, no step logged yet)"
    per_step = get("batch_size") * get("grad_accum") * get("block_size")
    eta = (total - step) * per_step / max(last["tokens_per_s"], 1) / 60
    return (f"{arm:6s} {step:4d}/{total} ({step / max(total, 1):4.0%})  loss {last.get('ntp', float('nan')):.3f}"
            f"  {last['tokens_per_s']:,.0f} tok/s  about {eta:.1f} min left")


while True:
    dirs = sorted(d for d in RUNS.glob("*") if pattern in d.name and (d / "config.yaml").exists())
    print("\033[2J\033[H" + f"{datetime.now():%H:%M:%S}  {pattern or 'all runs'}: {len(dirs)} started "
          f"\n" +"\n".join(summary(d) for d in dirs) + "\n\nCtrl+C closes this view only.",
          flush=True)
    time.sleep(5)
