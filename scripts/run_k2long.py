"""k = 2 check with long training (PREREG Amendment 8, exploratory).
Two-step continuations (4 modes at b = 2, 16 at b = 4) with the large heads of the main synthetic runs:
  A3 K=64, head_hidden 1024 -> 9.0M params (H2b mixture)
  A4 flow_ctx 512, flow_hidden 2560 -> 8.8M params (E1b large flow)
30,000 steps, mu 0.01, lam 0.1, 64 Euler steps, seeds 0-2. Resumable.
Run inside Ubuntu from the project root:  python scripts/run_k2long.py   (--dry lists the jobs)
"""
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
MU, LAM, STEPS, PHASE = 0.01, 0.1, 30000, "k2long"
BASE = dict(head_hidden=1024, flow_ctx=512, flow_hidden=1024, euler_steps=64)
VARIANTS = {"A3large": dict(arm="A3", K=64),
            "A4large": dict(arm="A4", K=8, flow_hidden=2560)}
PY = sys.executable


def jobs():
    return [dict(BASE, **v, b=b, k=2, seed=s, name=n) for s in range(3) for b in (2, 4) for n, v in VARIANTS.items()]


def match(c, j):
    keys = ("arm", "b", "k", "seed", "head_hidden", "flow_ctx", "flow_hidden", "euler_steps")
    return c.get("max_steps") == STEPS and all(c.get(x) == j[x] for x in keys) and (j["arm"] != "A3" or c["K"] == j["K"])


def runs(j, done):
    out = []
    for d in (ROOT / "runs").glob(f"{PHASE}-*"):
        if (d / "DONE").exists() == done and (done or (d / "ckpt.pt").exists()):
            if match(yaml.safe_load((d / "config.yaml").read_text()), j):
                out.append(d)
    return out


def main():
    todo = [j for j in jobs() if not runs(j, True)]
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {len(jobs())} jobs, {len(todo)} to run", flush=True)
    if "--dry" in sys.argv:
        for j in todo:
            print(j)
        return
    for i, j in enumerate(todo, 1):
        t = time.time()
        old = runs(j, False)
        if old:
            args = [PY, "train.py", "--approved", "--resume", str(max(old, key=lambda d: d.stat().st_mtime))]
        else:
            args = [PY, "train.py", "--approved", "--config", "configs/synthetic.yaml", f"phase={PHASE}", f"mu={MU}",
                    f"lam={LAM}", f"max_steps={STEPS}", "eval_every=1000", "log_every=250", "ckpt_minutes=10"] \
                + [f"{k}={v}" for k, v in j.items() if k != "name"]
        r = subprocess.run(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        tail = (r.stdout.strip().splitlines() or [""])[-1]
        print(f"[{time.strftime('%H:%M:%S')}] k2long {i}/{len(todo)} {j['name']} b={j['b']} seed {j['seed']} "
              f"exit={r.returncode} {(time.time() - t) / 60:.1f} min | {tail[:150]}", flush=True)
        if r.returncode:
            print(r.stdout[-1500:], flush=True)
            if i <= 2:
                print("a first run failed: stopping", flush=True)
                sys.exit(1)
    print("K2LONG_FINISHED", flush=True)


if __name__ == "__main__":
    main()
