#!/usr/bin/env bash
# mu sweep on A1, seed 0 (rule agreed 2026-11-25: largest mu with val NTP within 1% of the best mu).
# Run inside Ubuntu from the project root:  bash scripts/mu_sweep.sh
cd "$(dirname "$0")/.." || exit 1
export PYTHONDONTWRITEBYTECODE=1 CC=$HOME/envs/btc/bin/zigcc
PY=~/envs/btc/bin/python
for mu in 0 0.00003 0.0001 0.0003 0.001 0.003 0.01; do
  echo "=== synthetic b=4 mu=$mu $(date +%T)"
  $PY train.py --config configs/synthetic.yaml phase=musweep$mu b=4 max_steps=3000 arm=A1 mu=$mu 2>&1 | grep -v 'Warning\|warn_once' | tail -1
  echo "=== tinystories mu=$mu $(date +%T)"
  $PY train.py --config configs/tinystories.yaml phase=musweep$mu-text max_steps=2000 arm=A1 mu=$mu 2>&1 | grep -v 'Warning\|warn_once' | tail -1
done
echo "MUSWEEP_FINISHED $(date +%T)"
