"""Resumable S grid on real text (CLAUDE.md §6 'Real text, small', S part). NEEDS THE USER'S APPROVAL (about 15 h).
Arms at the lambda chosen in the Gate 3 sweep (NOTES 2026-11-29 08:45, selection by val NTP on seed 0):
  A0 (mu 0), A0s, A1 0.1, A2 0.03, A3 K8 0.1, A4 1.0; mu = 0.00003 for all but A0.
  A3 K4 dropped by PREREG Amendment 3 (2026-11-29), before any grid result.
Seeds 1, 2, 3 (not 0): the seed-0 sweep run of each arm was picked as the best of 4 lambdas on that seed, so
reusing it would bias that arm low (winner's curse); seed 0 is reported separately. See NOTES for this deviation.
Run inside Ubuntu from the project root:  python scripts/run_s_grid.py   (--dry lists the jobs)
"""
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
MU, SEEDS, PHASE = 0.00003, (1, 2, 3), "sgrid"
ARMS = [dict(arm="A0", lam=0.0, K=8), dict(arm="A0s", lam=0.0, K=8), dict(arm="A1", lam=0.1, K=8),
        dict(arm="A2", lam=0.03, K=8), dict(arm="A3", lam=0.1, K=8),
        dict(arm="A4", lam=1.0, K=8)]
PY = sys.executable


def jobs():  # seed-major order: a complete seed of every arm finishes before the next seed starts
    return [dict(a, seed=s) for s in SEEDS for a in ARMS]


def same(c, j):
    return (c["arm"] == j["arm"] and c["lam"] == j["lam"] and c["seed"] == j["seed"]
            and float(c["mu"]) == (0.0 if j["arm"] == "A0" else MU) and (j["arm"] != "A3" or c["K"] == j["K"]))


def runs_of(j, done):
    out = []
    for d in (ROOT / "runs").glob(f"{PHASE}_*"):
        if (d / "DONE").exists() == done and (done or (d / "ckpt.pt").exists()):
            if same(yaml.safe_load((d / "config.yaml").read_text()), j):
                out.append(d)
    return out


def unfinished(j):
    """Most recent started-but-not-finished run of this job with a checkpoint (after a crash, pause or power-off)."""
    found = runs_of(j, done=False)
    return max(found, key=lambda d: d.stat().st_mtime) if found else None


def diverged(d):
    """PREREG Amendment 4 rule: grad norm > 3 after step 100, or final val NTP > lowest val NTP + 0.05."""
    import json
    rows = [json.loads(l) for l in open(d / "log.jsonl")]
    vals = [r["val_ntp"] for r in rows if r.get("event") in ("eval", "final")]
    gmax = max((r.get("grad_norm", 0) for r in rows if r.get("step", 0) > 100), default=0)
    return gmax > 3 or (bool(vals) and vals[-1] > min(vals) + 0.05)


H3_ARMS = [a for a in ARMS if a["arm"] not in ("A0", "A0s")]
A0, A0S = ARMS[0], ARMS[1]
EXTRA_SEEDS = (4, 5, 6)


def clean(a, s):   # True / False for a finished run, None if not run (or not finished)
    d = runs_of(dict(a, seed=s), done=True)
    return None if not d else not diverged(d[0])


def replacement_jobs():
    """Next batch of replacement jobs (PREREG Amendment 4), or [] when every arm has 3 clean (pairs) or the cap is hit."""
    seeds = SEEDS + EXTRA_SEEDS
    for s in EXTRA_SEEDS:
        need = []
        for a in H3_ARMS:
            pairs = sum(1 for t in seeds if t < s and clean(a, t) and clean(A0S, t))
            if pairs < 3 and clean(a, s) is None:
                need.append(a)
        if need and clean(A0S, s) is None:
            need = [A0S] + need
        if sum(1 for t in seeds if t < s and clean(A0, t)) < 3 and clean(A0, s) is None:
            need = [A0] + need
        if need:
            return [dict(a, seed=s) for a in need]
    return []


def run_job(j):
    old = unfinished(j)
    if old:  # never restart a run from zero if it has a checkpoint
        print(f"[{time.strftime('%H:%M:%S')}] resuming {old.name}", flush=True)
        args = [PY, "train.py", "--approved", "--resume", str(old)]
    else:  # checkpoint every 10 min so a power-off loses at most about 10 min
        mu = 0.0 if j["arm"] == "A0" else MU
        args = [PY, "train.py", "--approved", "--config", "configs/text_s.yaml", f"phase={PHASE}",
                f"mu={mu:f}", "ckpt_minutes=10"] + [f"{k}={v}" for k, v in j.items()]
        print(f"[{time.strftime('%H:%M:%S')}] starting {j}", flush=True)
    return subprocess.run(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def run_all(todo, label):
    done_t = []
    for i, j in enumerate(todo, 1):
        t = time.time()
        r = run_job(j)
        tail = (r.stdout.strip().splitlines() or [""])[-1]
        done_t.append(time.time() - t)
        eta = (len(todo) - i) * sum(done_t) / len(done_t) / 3600
        print(f"[{time.strftime('%H:%M:%S')}] {label} {i}/{len(todo)} {j} exit={r.returncode} "
              f"{done_t[-1] / 60:.1f} min, about {eta:.1f} h left | {tail[:150]}", flush=True)
        if r.returncode:
            print(r.stdout[-1500:], flush=True)
            if i <= 2:
                print("a first run failed: stopping", flush=True)
                sys.exit(1)


def main():
    todo = [j for j in jobs() if not runs_of(j, done=True)]
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {len(jobs())} jobs, {len(todo)} to run", flush=True)
    if "--dry" in sys.argv:
        for j in todo:
            print(j, "resume " + unfinished(j).name if unfinished(j) else "new")
        div = [d.name for d in (ROOT / "runs").glob(f"{PHASE}_*") if (d / "DONE").exists() and diverged(d)]
        print("diverged so far:", div)
        print("replacement jobs if the grid ended now:", replacement_jobs())
        return
    run_all(todo, "grid")
    if "--no-replace" in sys.argv:  # night 1 of the NPL plan: seeds 1-3 only; replacements need a separate yes
        print("SGRID_SEEDS_DONE (replacement seeds not run)", flush=True)
        print("replacement jobs pending:", replacement_jobs(), flush=True)
        return
    tried = []
    while True:  # replacement seeds for diverged runs (PREREG Amendment 4)
        extra = [j for j in replacement_jobs() if j not in tried]   # a crashed job is not retried forever
        if not extra:
            break
        tried += extra
        print(f"[{time.strftime('%H:%M:%S')}] replacement batch: {extra}", flush=True)
        run_all(extra, "replace")
    print("SGRID_FINISHED", flush=True)


if __name__ == "__main__":
    main()
