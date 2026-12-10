#!/usr/bin/env bash
# PREREG Amendment 11: wait for the M eval chain, train A1 M seed 1, then run its evals. Log: ~/btc-data/m_a1.log
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=. TIKTOKEN_CACHE_DIR=~/btc-data/tiktoken HF_HOME=~/btc-data/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 CC=~/envs/btc/bin/zigcc
LOG=~/btc-data/m_a1.log
exec 8>~/btc-data/m_a1.lock; flock -n 8 || { echo "[$(date '+%F %T')] already running" >> $LOG; exit 0; }
echo "[$(date '+%F %T')] waiting for the M eval chain" >> $LOG
until grep -q M_EVAL_FINISHED ~/btc-data/eval_m.log; do sleep 60; done
exec 9>~/btc-data/autorun.lock; flock 9   # one GPU job at a time
~/envs/btc/bin/python scripts/run_m_a1.py >> $LOG 2>&1 || { echo "A1 M RUN FAILED" >> $LOG; exit 1; }
exec 9>&-   # release so the eval chains can take the lock
bash scripts/eval_mgrid.sh; bash scripts/eval_mgrid_a1.sh
echo "[$(date '+%F %T')] M_A1_CHAIN_DONE" >> $LOG
