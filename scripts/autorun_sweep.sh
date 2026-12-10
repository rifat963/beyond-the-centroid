#!/usr/bin/env bash
# Restart-safe chain (user request 2026-11-26): Qwen entropy cache -> Peelle check -> lambda sweep.
# Started at Windows logon by a Startup-folder entry (btc_sweep.vbs) and safe to start any number of times:
# a lock allows one copy; finished steps are skipped; an unfinished training run resumes from its last checkpoint.
# Log: ~/btc-data/autorun.log. Stops doing anything once the sweep has finished.
exec 9> ~/btc-data/autorun.lock
flock -n 9 || exit 0                       # another copy is already running
LOG=~/btc-data/autorun.log
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> $LOG; }
grep -q LAMSWEEP_FINISHED ~/btc-data/lamsweep.log 2>/dev/null && { say "sweep already finished: nothing to do"; exit 0; }
cd "$(dirname "$0")/.." || exit 1
export PYTHONDONTWRITEBYTECODE=1 TIKTOKEN_CACHE_DIR=~/btc-data/tiktoken HF_HOME=~/btc-data/hf HF_HUB_OFFLINE=1 \
       CC=$HOME/envs/btc/bin/zigcc
PY=~/envs/btc/bin/python
say "autorun start"
while pgrep -f 'qwen_after.sh|eval.entropy_buckets|eval.human_norms' > /dev/null; do sleep 60; done   # tonight's queued job
if [ ! -s ~/btc-data/entropy/qwen_entropy.npz ]; then
  say "Qwen entropy cache: start"; $PY -m eval.entropy_buckets qwen >> ~/btc-data/qwen.log 2>&1; say "Qwen cache exit=$?"
fi
if [ ! -s ~/btc-data/entropy/peelle.json ]; then
  say "Peelle check: start"; $PY -m eval.human_norms peelle >> ~/btc-data/qwen.log 2>&1; say "Peelle exit=$?"
fi
say "lambda sweep: start or resume"
$PY scripts/lambda_sweep.py >> ~/btc-data/lamsweep.log 2>&1
say "lambda sweep exit=$?"
