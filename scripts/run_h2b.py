"""Resumable H2b grid (PREREG.md, section H2b; approved by the user 2026-11-26). Skips finished runs, so it can be
stopped and restarted. Run inside Ubuntu from the project root:
  python scripts/run_h2b.py            (--dry lists the jobs)
"""
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
MU, LAM, STEPS = 0.01, 0.1, 30000
HEADS = dict(head_hidden=1024, flow_ctx=512, flow_hidden=1024, euler_steps=64)  # H2b heads, every arm
PY = sys.executable


def jobs():
    def job(arm, b, seed, K=8):
        return dict(arm=arm, b=b, seed=seed, k=1, K=K)

    out = [job("A3", 1, 0, K=64), job("A4", 1, 0)]  # b = 1 controls first: they also catch crashes early
    for seed in range(5):
        out += [job("A2", 8, seed), job("A3", 8, seed, K=64), job("A4", 8, seed), job("A1", 8, seed)]
    return out


def finished(j):
    for d in (ROOT / "runs").glob("h2b-*"):
        if (d / "DONE").exists() and (d / "final.json").exists():
            c = yaml.safe_load((d / "config.yaml").read_text())
            if c["max_steps"] == STEPS and c["mu"] == MU and c["lam"] == LAM \
                    and all(c.get(x) == v for x, v in HEADS.items()) \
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
        args = [PY, "train.py", "--approved", "--config", "configs/synthetic.yaml", "phase=h2b", f"mu={MU}",
                f"lam={LAM}", f"max_steps={STEPS}", "eval_every=1000", "log_every=250"] \
            + [f"{k}={v}" for k, v in {**HEADS, **j}.items()]
        r = subprocess.run(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        tail = (r.stdout.strip().splitlines() or [""])[-1]
        done_t.append(time.time() - t)
        eta = (len(todo) - i) * sum(done_t) / len(done_t) / 3600
        print(f"[{time.strftime('%H:%M:%S')}] {i}/{len(todo)} {j} exit={r.returncode} {done_t[-1] / 60:.1f} min, "
              f"about {eta:.1f} h left | {tail[:150]}", flush=True)
        if r.returncode:
            print(r.stdout[-1500:], flush=True)
            if i <= 2:
                print("a first run failed: stopping", flush=True)
                sys.exit(1)
    print("H2B_FINISHED", flush=True)


if __name__ == "__main__":
    main()
