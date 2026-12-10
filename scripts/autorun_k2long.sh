#!/usr/bin/env bash
# k = 2 long runs (PREREG Amendment 8). Restart-safe: finished runs are skipped. Log: ~/btc-data/k2long.log
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=. TIKTOKEN_CACHE_DIR=~/btc-data/tiktoken HF_HOME=~/btc-data/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 CC=~/envs/btc/bin/zigcc
LOG=~/btc-data/k2long.log
exec 9>~/btc-data/k2long.lock; flock -n 9 || { echo "[$(date '+%F %T')] already running" >> $LOG; exit 0; }
~/envs/btc/bin/python scripts/run_k2long.py >> $LOG 2>&1 || { echo "RUNS FAILED" >> $LOG; exit 1; }
echo "[$(date '+%F %T')] K2LONG_CHAIN_DONE" >> $LOG
