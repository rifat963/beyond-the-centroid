#!/usr/bin/env bash
# NPL plan night 1 (user approved 2026-11-29): finish the S grid seeds 1-3 (A4 seed 2 resumes, then seed 3).
# No replacement seeds, no evals. Restart-safe: started at logon by btc_sweep.vbs; one copy at a time (lock).
exec 9> ~/btc-data/autorun.lock
flock -n 9 || exit 0
LOG=~/btc-data/autorun.log
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> $LOG; }
grep -q SGRID_SEEDS_DONE ~/btc-data/sgrid.log 2>/dev/null && { say "night 1 already finished: nothing to do"; exit 0; }
cd "$(dirname "$0")/.." || exit 1
export PYTHONDONTWRITEBYTECODE=1 TIKTOKEN_CACHE_DIR=~/btc-data/tiktoken HF_HOME=~/btc-data/hf HF_HUB_OFFLINE=1 \
       CC=$HOME/envs/btc/bin/zigcc
say "night 1 (seeds 1-3): start or resume"
~/envs/btc/bin/python scripts/run_s_grid.py --no-replace >> ~/btc-data/sgrid.log 2>&1
say "night 1 exit=$?"
