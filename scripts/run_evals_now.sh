#!/usr/bin/env bash
# Run the evaluation chain on the checkpoints that exist now (user approved 2026-11-29, after the S grid was stopped).
# Restart-safe: eval_after_grid.sh skips (run, task) pairs that already succeeded. Log: ~/btc-data/eval.log
exec 9> ~/btc-data/autorun.lock
flock -n 9 || { echo "another chain holds the lock"; exit 0; }
cd "$(dirname "$0")/.." || exit 1
export PYTHONDONTWRITEBYTECODE=1 TIKTOKEN_CACHE_DIR=~/btc-data/tiktoken HF_HOME=~/btc-data/hf HF_HUB_OFFLINE=1 \
       HF_DATASETS_OFFLINE=1 CC=$HOME/envs/btc/bin/zigcc PYTHONPATH=.
echo "[$(date '+%Y-%m-%d %H:%M:%S')] evals on existing checkpoints: start" >> ~/btc-data/autorun.log
bash scripts/eval_after_grid.sh
echo "[$(date '+%Y-%m-%d %H:%M:%S')] evals exit=$?" >> ~/btc-data/autorun.log
