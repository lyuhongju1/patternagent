#!/usr/bin/env bash
# WP2 comparison chain (bench/COMPARE_PLAN.md). Runs every arm, then the
# analysis; resumable, no API cost.
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
W=${WORKERS:-6}
for arm in screen_linear screen_rank exhaustive screen_dcor screen_hsic screen_mi; do
  echo "== $arm ($(date +%H:%M))"
  "$PY" bench/run_compare.py "$arm" --workers "$W" 2>&1 | tail -3
  [ "${PIPESTATUS[0]}" -eq 0 ] || echo "ARM $arm FAILED; continuing"
done
echo "== analysis ($(date +%H:%M))"
"$PY" bench/analyze_compare.py | tee bench/results/compare_analysis.txt
