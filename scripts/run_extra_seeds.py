"""Extra S-grid seeds for the H3 test (PREREG Amendment 3 item 3, with Amendment 4 item 4). Approved by the user
2026-12-02 (12 runs, about 10 h). All four H3 arms were "inconclusive" under Holm at 3 seeds, so each gets two more
seeds, using the next unused seeds: A1, A3K8, A4 -> 4, 5. A2 first fills its missing pair (seed 2 diverged) with
seed 4 (Amendment 4), then 5, 6. A0s runs every seed any arm uses: 4, 5, 6. A0 replacement seeds are not run (A0 is
not in the H3 test; not approved). Resumable: finished runs are skipped, unfinished ones resume from checkpoint.
Run inside Ubuntu from the project root:  python scripts/run_extra_seeds.py   (--dry lists the jobs)
"""
import sys
import time

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from run_s_grid import ARMS, run_all, runs_of, unfinished  # noqa: E402

BY = {a["arm"]: a for a in ARMS}
PLAN = {4: ["A0s", "A1", "A2", "A3", "A4"], 5: ["A0s", "A1", "A2", "A3", "A4"], 6: ["A0s", "A2"]}
JOBS = [dict(BY[arm], seed=s) for s, arms in PLAN.items() for arm in arms]   # seed-major
assert len(JOBS) == 12


def main():
    todo = [j for j in JOBS if not runs_of(j, done=True)]
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {len(JOBS)} jobs, {len(todo)} to run", flush=True)
    if "--dry" in sys.argv:
        for j in todo:
            print(j, "resume " + unfinished(j).name if unfinished(j) else "new")
        return
    run_all(todo, "extra")
    print("EXTRA_SEEDS_FINISHED", flush=True)


if __name__ == "__main__":
    main()
