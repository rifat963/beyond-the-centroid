"""M-size text runs (PREREG Amendment 9). Resumable: finished runs are skipped, unfinished ones resume from ckpt.
1. Stability check: A0, size M, seed 1, 2,000 steps (phase mcheck). The grid starts only if it passes.
2. Grid: A0s, A3 K=8 lam 0.1 (A1 dropped, Amendment 9 item 5); mu 3e-5; seeds 1-3 seed-major; 1B tokens (phase mgrid).
Replacement seeds for diverged runs are NOT run here (Amendment 9 item 3: each batch needs the user's yes).
Run inside Ubuntu from the project root:  python scripts/run_m_grid.py   (--dry lists the jobs)
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

from scripts.run_s_grid import diverged

ROOT = Path(__file__).resolve().parent.parent
MU, SEEDS, TOKENS = 0.00003, (1, 2, 3), 1_000_000_000
ARMS = [dict(arm="A0s", lam=0.0, K=8), dict(arm="A3", lam=0.1, K=8)]  # A1 dropped: PREREG Amendment 9 item 5
CHECK = dict(arm="A0", lam=0.0, K=8, seed=1)
PY = sys.executable


def jobs():  # seed-major order
    return [dict(a, seed=s) for s in SEEDS for a in ARMS]


def runs_of(phase, j, done):
    out = []
    for d in (ROOT / "runs").glob(f"{phase}_M_*"):
        if (d / "DONE").exists() == done and (done or (d / "ckpt.pt").exists()):
            c = yaml.safe_load((d / "config.yaml").read_text())
            if c["arm"] == j["arm"] and c["lam"] == j["lam"] and c["seed"] == j["seed"] and c["K"] == j["K"]:
                out.append(d)
    return out


def run(phase, j, extra):
    old = runs_of(phase, j, done=False)
    if old:  # never restart from zero if a checkpoint exists
        d = max(old, key=lambda x: x.stat().st_mtime)
        print(f"[{time.strftime('%H:%M:%S')}] resuming {d.name}", flush=True)
        args = [PY, "train.py", "--approved", "--resume", str(d)]
    else:
        mu = 0.0 if j["arm"] == "A0" else MU
        args = [PY, "train.py", "--approved", "--config", "configs/text_s.yaml", "size=M", f"phase={phase}",
                f"mu={mu:f}", "ckpt_minutes=10"] + extra + [f"{k}={v}" for k, v in j.items()]
        print(f"[{time.strftime('%H:%M:%S')}] starting {phase} {j}", flush=True)
    return subprocess.run(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def check_passed(d):
    """Amendment 9 item 1: no NaN/inf, grad norm <= 3 after step 100, final val NTP below the step-1000 val NTP."""
    rows = [json.loads(line) for line in open(d / "log.jsonl")]
    grads = [r["grad_norm"] for r in rows if "grad_norm" in r]
    vals = {r["step"]: r["val_ntp"] for r in rows if r.get("event") in ("eval", "final")}
    finite = all(g == g and g < float("inf") for g in grads) and all(v == v for v in vals.values())
    gmax = max((r["grad_norm"] for r in rows if "grad_norm" in r and r["step"] > 100), default=0)
    v1000 = vals.get(1000, min(vals.values()))
    last = vals[max(vals)]
    speed = [r["tokens_per_s"] for r in rows if "tokens_per_s" in r]
    print(f"stability check {d.name}: finite={finite} max grad after 100 = {gmax:.2f}, val@1000 {v1000:.4f} -> "
          f"final {last:.4f}, tokens/s {speed[-1] if speed else '?'}", flush=True)
    if speed:
        print(f"grid ETA: {len(jobs()) * TOKENS / speed[-1] / 3600:.1f} h for {len(jobs())} runs", flush=True)
    return finite and gmax <= 3 and last < v1000


def main():
    todo = [j for j in jobs() if not runs_of("mgrid", j, done=True)]
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {len(jobs())} M jobs, {len(todo)} to run", flush=True)
    if "--dry" in sys.argv:
        print("check done:", [d.name for d in runs_of("mcheck", CHECK, True)])
        for j in todo:
            print(j)
        return
    if not runs_of("mcheck", CHECK, True):
        r = run("mcheck", CHECK, ["max_steps=2000"])
        print((r.stdout.strip().splitlines() or [""])[-1][:200], flush=True)
        if r.returncode:
            print(r.stdout[-1500:], "\nstability check crashed: grid not started", flush=True)
            sys.exit(1)
    if not check_passed(runs_of("mcheck", CHECK, True)[0]):
        print("STABILITY CHECK FAILED: grid not started (Amendment 9 item 1)", flush=True)
        sys.exit(1)
    for i, j in enumerate(todo, 1):
        t = time.time()
        r = run("mgrid", j, [f"max_tokens={TOKENS}"])
        tail = (r.stdout.strip().splitlines() or [""])[-1]
        print(f"[{time.strftime('%H:%M:%S')}] mgrid {i}/{len(todo)} {j} exit={r.returncode} "
              f"{(time.time() - t) / 60:.1f} min | {tail[:150]}", flush=True)
        if r.returncode:
            print(r.stdout[-1500:], flush=True)
            if i == 1:
                sys.exit(1)
        else:
            d = runs_of("mgrid", j, True)
            if d and diverged(d[0]):
                print(f"  diverged by the Amendment 4 rule: {d[0].name}", flush=True)
    print("MGRID_FINISHED", flush=True)


if __name__ == "__main__":
    main()
