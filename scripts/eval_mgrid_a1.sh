#!/usr/bin/env bash
# Extra M evals once the A1 M run exists (PREREG Amendment 11): Provo for A1, decile table with A1, noise baseline at M.
exec 9> ~/btc-data/autorun.lock
flock -n 9 || { echo "another chain holds the lock"; exit 0; }
cd "$(dirname "$0")/.." || exit 1
export PYTHONDONTWRITEBYTECODE=1 TIKTOKEN_CACHE_DIR=~/btc-data/tiktoken HF_HOME=~/btc-data/hf HF_HUB_OFFLINE=1 \
       HF_DATASETS_OFFLINE=1 CC=$HOME/envs/btc/bin/zigcc PYTHONPATH=.
PY=~/envs/btc/bin/python; M=~/btc-data/evaldone; LOG=~/btc-data/eval_m.log
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> $LOG; }
step() { local mk="$M/$(basename "$1").$2"; [ -f "$mk" ] && return 0; local run=$1 task=$2; shift 2
  say "start $task $(basename "$run")"
  if "$@" >> $LOG 2>&1; then touch "$mk"; say "ok $task $(basename "$run")"; else say "FAILED $task $(basename "$run")"; fi; }
A1=$(ls -d runs/mgrid_M_A1_* | while read d; do [ -f "$d/DONE" ] && echo "$d"; done)
[ -n "$A1" ] || { say "no finished A1 M run"; exit 1; }
LATENT=$(ls -d runs/mgrid_M_A1_* runs/mgrid_M_A3K8_* | while read d; do [ -f "$d/DONE" ] && echo "$d"; done)
step "$A1" provo $PY -m eval.human_norms provo $A1
step mgrid entropy_table_M_A1 $PY -m eval.entropy_buckets table $LATENT --name entropy_table_M_A1
step mgrid noise_baseline_M $PY -m scripts.noise_baseline $A1 --out ~/btc-data/entropy --name noise_baseline_M
say "M_A1_EVAL_FINISHED (check FAILED lines above)"
