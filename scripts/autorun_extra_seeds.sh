#!/usr/bin/env bash
# Extra seeds 4-6 (scripts/run_extra_seeds.py), then the per-run evaluation chain for the new runs.
# Restart-safe: both steps skip finished work. Log: ~/btc-data/extra_seeds.log
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=. TIKTOKEN_CACHE_DIR=~/btc-data/tiktoken HF_HOME=~/btc-data/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 CC=~/envs/btc/bin/zigcc
LOG=~/btc-data/extra_seeds.log
exec 9>~/btc-data/extra_seeds.lock; flock -n 9 || { echo "[$(date '+%F %T')] already running" >> $LOG; exit 0; }
~/envs/btc/bin/python scripts/run_extra_seeds.py >> $LOG 2>&1 || { echo "RUNS FAILED" >> $LOG; exit 1; }
echo "[$(date '+%F %T')] starting eval chain" >> $LOG
bash scripts/eval_after_grid.sh
echo "[$(date '+%F %T')] EXTRA_CHAIN_DONE" >> $LOG
