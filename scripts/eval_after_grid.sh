#!/usr/bin/env bash
# Evaluation chain after the S grid (PREREG Amendment 3). Called by autorun_grid.sh once SGRID_FINISHED is logged.
# Restart-safe: each (run, task) writes a marker in ~/btc-data/evaldone/ when it succeeds and is skipped next time.
# A failing task is logged and skipped (fixed by hand later); it never blocks the others.
# Order: headline first (latent scores by entropy decile), then the H3 primary outcome (test NTP), then secondary.
cd "$(dirname "$0")/.." || exit 1
PY=~/envs/btc/bin/python
M=~/btc-data/evaldone; mkdir -p $M
LOG=~/btc-data/eval.log
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> $LOG; }
step() {  # step <run> <task> <command...>
  local run=$1 task=$2; shift 2
  local mk="$M/$(basename "$run").$task"
  [ -f "$mk" ] && return 0
  say "start $task $(basename "$run")"
  if "$@" >> $LOG 2>&1; then touch "$mk"; say "ok $task $(basename "$run")"; else say "FAILED $task $(basename "$run")"; fi
}
# S grid runs (seeds 1-3) plus the seed-0 sweep run of each arm at its selected lambda (reported separately)
RUNS=$(ls -d runs/sgrid_S_* | while read d; do [ -f "$d/DONE" ] && echo "$d"; done)
SEED0="$(for d in runs/lamsweep_S_A0_0.0_0_* runs/lamsweep_S_A0s_0.0_0_* runs/lamsweep_S_A1_0.1_0_* \
          runs/lamsweep_S_A2_0.03_0_* runs/lamsweep_S_A3K8_0.1_0_* runs/lamsweep_S_A4_1.0_0_*; do
          [ -f "$d/DONE" ] && echo "$d"; done)"   # only finished runs (crashed A0s attempts have no checkpoint)
LATENT=$(for r in $RUNS $SEED0; do case "$r" in *_A0_*|*_A0s_*) ;; *) echo "$r";; esac; done)
say "eval chain start: $(echo $RUNS | wc -w) grid runs, $(echo $SEED0 | wc -w) seed-0 runs"
for r in $LATENT; do step "$r" latent $PY -m eval.entropy_buckets latent "$r"; done
step all entropy_table $PY -m eval.entropy_buckets table $LATENT
step all provo $PY -m eval.human_norms provo $LATENT
for r in $RUNS $SEED0; do step "$r" test_ppl $PY -m eval.perplexity "$r" --data ~/btc-data/bin/fineweb-edu/test; done
for t in wikitext blimp lambada; do for r in $RUNS $SEED0; do step "$r" $t $PY -m eval.lm_benchmarks $t "$r"; done; done
for r in $RUNS $SEED0; do step "$r" probes $PY -m eval.probes "$r"; done
# Judge robustness (PREREG Amendment 6): second reference model, Qwen3-1.7B-Base
step all q17_cache env BTC_REF=qwen3_1_7b $PY -m eval.entropy_buckets qwen
step all q17_table env BTC_REF=qwen3_1_7b $PY -m eval.entropy_buckets table $LATENT
step all q17_peelle env BTC_REF=qwen3_1_7b $PY -m eval.human_norms peelle
step all judge_agreement $PY scripts/judge_agreement.py
say "EVAL_FINISHED (check FAILED lines above)"
