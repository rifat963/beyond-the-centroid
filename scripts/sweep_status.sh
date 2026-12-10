#!/usr/bin/env bash
# One-screen status of the restart-safe chain (S grid since 2026-11-29; lambda sweep before).
# From PowerShell:  wsl -d Ubuntu -- bash scripts/sweep_status.sh   (from the repository root)
echo "now $(date '+%Y-%m-%d %H:%M:%S')"
echo "--- chain log";  tail -6 ~/btc-data/autorun.log 2>/dev/null
echo "--- S grid";     grep -c 'exit=0' ~/btc-data/sgrid.log 2>/dev/null | sed 's/$/ of 18 runs done/'
grep -E 'exit=[1-9]|starting|resuming|FINISHED' ~/btc-data/sgrid.log 2>/dev/null | tail -3 | cut -c1-140
d=$(ls -td "$(dirname "$0")/.."/runs/sgrid_* 2>/dev/null | head -1)
[ -n "$d" ] && { echo "current run: $(basename "$d")"; tail -1 "$d/log.jsonl" | cut -c1-160; }
echo "--- GPU"; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
