#!/usr/bin/env bash
# Evaluation chain for the M grid (PREREG Amendment 9 item 4; user approved 2026-12-08). Same tasks as eval_after_grid.sh
# for mgrid_M_* runs. Restart-safe through the same markers in ~/btc-data/evaldone/. The entropy table is written to
# entropy_table_M.json so the S table is never overwritten. A1 was dropped at M (Amendment 9 item 5): latent evals are A3K8 only.
exec 9> ~/btc-data/autorun.lock
flock -n 9 || { echo "another chain holds the lock"; exit 0; }
cd "$(dirname "$0")/.." || exit 1
export PYTHONDONTWRITEBYTECODE=1 TIKTOKEN_CACHE_DIR=~/btc-data/tiktoken HF_HOME=~/btc-data/hf HF_HUB_OFFLINE=1 \
       HF_DATASETS_OFFLINE=1 CC=$HOME/envs/btc/bin/zigcc PYTHONPATH=.
PY=~/envs/btc/bin/python
M=~/btc-data/evaldone; mkdir -p $M
LOG=~/btc-data/eval_m.log
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> $LOG; }
step() {
  local run=$1 task=$2; shift 2
  local mk="$M/$(basename "$run").$task"
  [ -f "$mk" ] && return 0
  say "start $task $(basename "$run")"
  if "$@" >> $LOG 2>&1; then touch "$mk"; say "ok $task $(basename "$run")"; else say "FAILED $task $(basename "$run")"; fi
}
RUNS=$(ls -d runs/mgrid_M_* | while read d; do [ -f "$d/DONE" ] && echo "$d"; done)
LATENT=$(for r in $RUNS; do case "$r" in *_A0_*|*_A0s_*) ;; *) echo "$r";; esac; done)
say "M eval chain start: $(echo $RUNS | wc -w) runs, $(echo $LATENT | wc -w) latent"
for r in $LATENT; do step "$r" latent $PY -m eval.entropy_buckets latent "$r"; done
step mgrid entropy_table_M $PY -m eval.entropy_buckets table $LATENT --name entropy_table_M
step mgrid provo $PY -m eval.human_norms provo $LATENT
for r in $RUNS; do step "$r" test_ppl $PY -m eval.perplexity "$r" --data ~/btc-data/bin/fineweb-edu/test; done
for t in wikitext blimp lambada; do for r in $RUNS; do step "$r" $t $PY -m eval.lm_benchmarks $t "$r"; done; done
for r in $RUNS; do step "$r" probes $PY -m eval.probes "$r"; done
say "M_EVAL_FINISHED (check FAILED lines above)"
