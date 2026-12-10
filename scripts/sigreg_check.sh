#!/usr/bin/env bash
# SIGReg placement check on TinyStories (REVIEW item 2a, 2026-11-26): A1, seed 0, 2,000 steps.
# SIGReg on the full trunk (plan) vs on h through the frozen 64-d projection P. Not a tuned experiment.
# Run inside Ubuntu from the project root:  bash scripts/sigreg_check.sh
cd "$(dirname "$0")/.." || exit 1
export PYTHONDONTWRITEBYTECODE=1 CC=$HOME/envs/btc/bin/zigcc
PY=~/envs/btc/bin/python
run() {  # phase mu where
  echo "=== $1 mu=$2 sigreg_on=$3 $(date +%T)"
  $PY train.py --config configs/tinystories.yaml phase=$1 max_steps=2000 arm=A1 mu=$2 sigreg_on=$3 2>&1 \
    | grep -v 'Warning\|warn_once' | tail -1
}
run sigcheck-proj-mu0.0003  0.0003 proj
run sigcheck-proj-mu0.003   0.003  proj
run sigcheck-trunk-mu0.0003 0.0003 trunk
run sigcheck-trunk-mu0.003  0.003  trunk
run sigcheck-mu0            0      trunk
echo "SIGCHECK_FINISHED $(date +%T)"
