#!/usr/bin/env bash
# Gate 2 sensitivity: A1 at b = 1 and 8, mu = 0.001, 3 seeds (PREREG.md). Run from the project root.
cd "$(dirname "$0")/.." || exit 1
export PYTHONDONTWRITEBYTECODE=1 CC=$HOME/envs/btc/bin/zigcc
PY=~/envs/btc/bin/python
for seed in 0 1 2; do
  for b in 1 8; do
    echo "=== A1 b=$b seed=$seed mu=0.001 $(date +%T)"
    $PY train.py --config configs/synthetic.yaml phase=gate2sens mu=0.001 max_steps=3000 arm=A1 b=$b seed=$seed 2>&1 | grep -v 'Warning\|warn_once' | tail -1
  done
done
echo "GATE2SENS_FINISHED $(date +%T)"
