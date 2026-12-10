#!/usr/bin/env bash
# Restart-safe S grid chain (same design as autorun_sweep.sh). Started at Windows logon by btc_sweep.vbs once the
# user approves the grid. Safe to start many times: a lock allows one copy; finished runs are skipped; an unfinished
# run resumes from its last checkpoint. After the grid: the evaluation chain (scripts/eval_after_grid.sh).
# Logs: ~/btc-data/autorun.log (steps), ~/btc-data/sgrid.log (runs), ~/btc-data/eval.log (evals).
exec 9> ~/btc-data/autorun.lock
flock -n 9 || exit 0
LOG=~/btc-data/autorun.log
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> $LOG; }
grep -q EVAL_FINISHED ~/btc-data/eval.log 2>/dev/null && { say "S grid and evals finished: nothing to do"; exit 0; }
cd "$(dirname "$0")/.." || exit 1
export PYTHONDONTWRITEBYTECODE=1 TIKTOKEN_CACHE_DIR=~/btc-data/tiktoken HF_HOME=~/btc-data/hf HF_HUB_OFFLINE=1 \
       CC=$HOME/envs/btc/bin/zigcc
if ! grep -q SGRID_FINISHED ~/btc-data/sgrid.log 2>/dev/null; then
  say "S grid: start or resume"
  ~/envs/btc/bin/python scripts/run_s_grid.py >> ~/btc-data/sgrid.log 2>&1
  say "S grid exit=$?"
fi
grep -q SGRID_FINISHED ~/btc-data/sgrid.log 2>/dev/null || exit 1
say "evals: start or resume"
bash scripts/eval_after_grid.sh
say "evals exit=$?"
