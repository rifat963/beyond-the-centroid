"""Resumable H2 synthetic grid (PREREG.md). A run is skipped if a finished run with the same settings exists,
so this can be stopped and restarted at any time. Run inside Ubuntu from the project root:
  python scripts/run_grid.py            (--dry lists the jobs)
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
MU, LAM, STEPS = 0.01, 0.1, 3000
PY = sys.executable


def jobs():
    def job(arm, b, seed, k=1, K=8):
        return dict(arm=arm, b=b, seed=seed, k=k, K=K)

    first = [job("A2", 8, 0), job("A3", 8, 0), job("A4", 8, 0)]  # bug check
    out = list(first)
    for seed in range(5):
        for b in (8, 4, 2, 1):
            out += [job("A2", b, seed), job("A3", b, seed, K=4), job("A3", b, seed, K=8), job("A4", b, seed)]
    for seed in (3, 4):
        out += [job("A1", b, seed) for b in (8, 4, 2, 1)]
    for seed in range(3):
        for b in (2, 4):
            out += [job("A1", b, seed, k=2), job("A2", b, seed, k=2), job("A3", b, seed, k=2), job("A4", b, seed, k=2)]
    seen, unique = set(), []
    for j in out:
        key = tuple(j.items())
        if key not in seen:
            seen.add(key)
            unique.append(j)
    return unique


def finished(j):
    for d in (ROOT / "runs").glob("*"):
        if (d / "DONE").exists() and (d / "final.json").exists():
            c = yaml.safe_load((d / "config.yaml").read_text())
            if c["data"] == "synthetic" and c["max_steps"] == STEPS and c["mu"] == MU and c["lam"] == LAM \
                    and c["graph_mode"] == "regular" and c["target"] == "span_only" \
                    and all(c[x] == j[x] for x in ("arm", "b", "seed", "k")) \
                    and (j["arm"] != "A3" or c["K"] == j["K"]):
                return True
    return False


def main():
    todo = [j for j in jobs() if not finished(j)]
    print(f"{len(jobs())} jobs, {len(todo)} to run", flush=True)
    if "--dry" in sys.argv:
        for j in todo:
            print(j)
        return
    done_t = []
    for i, j in enumerate(todo, 1):
        t = time.time()
        args = [PY, "train.py", "--config", "configs/synthetic.yaml", "phase=h2", f"mu={MU}", f"lam={LAM}",
                f"max_steps={STEPS}"] + [f"{k}={v}" for k, v in j.items()]
        r = subprocess.run(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        tail = (r.stdout.strip().splitlines() or [""])[-1]
        done_t.append(time.time() - t)
        eta = (len(todo) - i) * sum(done_t) / len(done_t) / 3600
        print(f"[{time.strftime('%H:%M:%S')}] {i}/{len(todo)} {j} exit={r.returncode} {done_t[-1] / 60:.1f} min, "
              f"about {eta:.1f} h left | {tail[:150]}", flush=True)
        if r.returncode:
            print(r.stdout[-1500:], flush=True)
            if i <= 3:
                print("a pilot run failed: stopping", flush=True)
                sys.exit(1)
    print("GRID_FINISHED", flush=True)


if __name__ == "__main__":
    main()
