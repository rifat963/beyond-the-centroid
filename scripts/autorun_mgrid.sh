#!/usr/bin/env bash
# M runs (PREREG Amendment 9), started after the k = 2 long runs release their lock. Restart-safe. Log: ~/btc-data/mgrid.log
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=. TIKTOKEN_CACHE_DIR=~/btc-data/tiktoken HF_HOME=~/btc-data/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 CC=~/envs/btc/bin/zigcc
LOG=~/btc-data/mgrid.log
exec 8>~/btc-data/mgrid.lock; flock -n 8 || { echo "[$(date '+%F %T')] already running" >> $LOG; exit 0; }
echo "[$(date '+%F %T')] waiting for the k2long runs to finish" >> $LOG
exec 9>~/btc-data/k2long.lock; flock 9; exec 9>&-   # one GPU job at a time
~/envs/btc/bin/python scripts/run_m_grid.py >> $LOG 2>&1 || { echo "MGRID STOPPED" >> $LOG; exit 1; }
echo "[$(date '+%F %T')] MGRID_CHAIN_DONE" >> $LOG
