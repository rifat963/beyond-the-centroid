"""One A1 M run, seed 1 (PREREG Amendment 11). Resumable through run_m_grid.run (resumes from ckpt if one exists)."""
import sys
import time

from scripts.run_m_grid import TOKENS, run, runs_of

J = dict(arm="A1", lam=0.1, K=8, seed=1)
if runs_of("mgrid", J, done=True):
    print("A1 M seed 1 already done", flush=True)
    sys.exit(0)
t = time.time()
r = run("mgrid", J, [f"max_tokens={TOKENS}"])
print(f"[{time.strftime('%H:%M:%S')}] A1 M seed 1 exit={r.returncode} {(time.time() - t) / 60:.1f} min | "
      f"{(r.stdout.strip().splitlines() or [''])[-1][:150]}", flush=True)
if r.returncode:
    print(r.stdout[-1500:], flush=True)
sys.exit(r.returncode)
