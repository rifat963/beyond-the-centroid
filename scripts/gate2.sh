#!/usr/bin/env bash
# Gate 2: synthetic, k = 1, 3 seeds. A1 at b = 1,2,4,8 and A0 at b = 1,8 (18 runs, about 2.5 min each).
# mu comes from the agreed rule applied to the synthetic sweep; lam = 0.1 is not tuned yet.
# Run inside Ubuntu from the project root:  bash scripts/gate2.sh
cd "$(dirname "$0")/.." || exit 1
export PYTHONDONTWRITEBYTECODE=1 CC=$HOME/envs/btc/bin/zigcc
PY=~/envs/btc/bin/python
MU=$($PY scripts/choose_mu.py synthetic) || exit 1
echo "mu for synthetic: $MU"
run() { $PY train.py --config configs/synthetic.yaml phase=gate2 mu=$MU max_steps=3000 "$@" 2>&1 | grep -v 'Warning\|warn_once' | tail -1; }
for seed in 0 1 2; do
  for b in 1 2 4 8; do
    echo "=== A1 b=$b seed=$seed $(date +%T)"; run arm=A1 b=$b seed=$seed
  done
  for b in 1 8; do
    echo "=== A0 b=$b seed=$seed $(date +%T)"; run arm=A0 b=$b seed=$seed
  done
done
echo "GATE2_FINISHED $(date +%T)"
