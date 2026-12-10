#!/usr/bin/env bash
# Full overnight chain for the NPL paper (set up 2026-11-29; starts only when the user says "run"):
# (1) S grid seeds 1-3 (A4 seed 2 resume + seed 3), no replacements; (2) all evals on finished S checkpoints,
# including the second-judge robustness check (Qwen3-1.7B-Base); (3) E1b parameter-matched heads (synthetic).
# Restart-safe: started at logon by btc_sweep.vbs; one copy (lock); every step skips finished work.
exec 9> ~/btc-data/autorun.lock
flock -n 9 || exit 0
LOG=~/btc-data/autorun.log
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> $LOG; }
grep -q E1B_FINISHED ~/btc-data/e1b.log 2>/dev/null && { say "full chain already finished: nothing to do"; echo CHAIN_DONE >> $LOG; exit 0; }
cd "$(dirname "$0")/.." || exit 1
export PYTHONDONTWRITEBYTECODE=1 TIKTOKEN_CACHE_DIR=~/btc-data/tiktoken HF_HOME=~/btc-data/hf HF_HUB_OFFLINE=1 \
       HF_DATASETS_OFFLINE=1 CC=$HOME/envs/btc/bin/zigcc PYTHONPATH=.
PY=~/envs/btc/bin/python
if ! grep -q SGRID_SEEDS_DONE ~/btc-data/sgrid.log 2>/dev/null; then
  say "chain 1/3: S grid seeds 1-3"; $PY scripts/run_s_grid.py --no-replace >> ~/btc-data/sgrid.log 2>&1; say "grid exit=$?"
fi
grep -q SGRID_SEEDS_DONE ~/btc-data/sgrid.log || { say "grid not finished: stopping"; exit 1; }
if ! grep -q EVAL_FINISHED ~/btc-data/eval.log 2>/dev/null; then
  say "chain 2/3: evals"; bash scripts/eval_after_grid.sh; say "evals exit=$?"
fi
say "chain 3/3: E1b"; $PY scripts/run_e1b.py >> ~/btc-data/e1b.log 2>&1; say "E1b exit=$?"
grep -q E1B_FINISHED ~/btc-data/e1b.log && say "CHAIN_DONE"
