"""Resumable lambda sweep on S, real text (CLAUDE.md fix 3, Gate 3). NEEDS THE USER'S APPROVAL (about 18 h).
Every latent arm gets the same grid: lambda in {0.03, 0.1, 0.3, 1.0}, seed 0, 0.4B tokens of FineWeb-Edu train,
mu = 0.00003 (the mu rule on A1, NOTES 2026-11-25). A0 and A0s at seed 0 are run once as references.
Selection rule (fixed before any result): per arm, the lambda with the lowest val NTP loss (val split, never test).
Run inside Ubuntu from the project root:  python scripts/lambda_sweep.py   (--dry lists the jobs)
"""
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
MU, LAMS, SEED = 0.00003, (0.03, 0.1, 0.3, 1.0), 0
PY = sys.executable


def jobs():
    out = [dict(arm="A0", lam=0.0, K=8), dict(arm="A0s", lam=0.0, K=8)]
    for lam in LAMS:
        out += [dict(arm="A1", lam=lam, K=8), dict(arm="A2", lam=lam, K=8), dict(arm="A3", lam=lam, K=4),
                dict(arm="A3", lam=lam, K=8), dict(arm="A4", lam=lam, K=8)]
    return out


def finished(j):
    for d in (ROOT / "runs").glob("lamsweep_*"):
        if (d / "DONE").exists():
            c = yaml.safe_load((d / "config.yaml").read_text())
            if c["arm"] == j["arm"] and c["lam"] == j["lam"] and c["mu"] == (0.0 if j["arm"] == "A0" else MU) \
                    and c["seed"] == SEED and (j["arm"] != "A3" or c["K"] == j["K"]):
                return True
    return False


def unfinished(j):
    """Most recent started-but-not-finished run of this job that has a checkpoint (after a crash or power-off)."""
    found = []
    for d in (ROOT / "runs").glob("lamsweep_*"):
        if not (d / "DONE").exists() and (d / "ckpt.pt").exists():
            c = yaml.safe_load((d / "config.yaml").read_text())
            if c["arm"] == j["arm"] and c["lam"] == j["lam"] and c["seed"] == SEED \
                    and (j["arm"] != "A3" or c["K"] == j["K"]):
                found.append(d)
    return max(found, key=lambda d: d.stat().st_mtime) if found else None


def main():
    todo = [j for j in jobs() if not finished(j)]
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {len(jobs())} jobs, {len(todo)} to run", flush=True)
    if "--dry" in sys.argv:
        for j in todo:
            print(j, "resume " + unfinished(j).name if unfinished(j) else "new")
        return
    done_t = []
    for i, j in enumerate(todo, 1):
        t = time.time()
        mu = 0.0 if j["arm"] == "A0" else MU
        old = unfinished(j)
        if old:  # never restart a run from zero if it has a checkpoint
            print(f"[{time.strftime('%H:%M:%S')}] resuming {old.name}", flush=True)
            args = [PY, "train.py", "--approved", "--resume", str(old)]
        else:  # checkpoint every 10 min so a power-off loses at most about 10 min
            args = [PY, "train.py", "--approved", "--config", "configs/text_s.yaml", "phase=lamsweep", f"seed={SEED}",
                    f"mu={mu}", "ckpt_minutes=10"] + [f"{k}={v}" for k, v in j.items()]
            print(f"[{time.strftime('%H:%M:%S')}] starting {j}", flush=True)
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
    print("LAMSWEEP_FINISHED", flush=True)


if __name__ == "__main__":
    main()
