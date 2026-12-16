#!/usr/bin/env bash
# Wide-table evaluation (bench/WIDE_PLAN.md, tag wide-v1): fixed arms, agent r1, survey, analysis.
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
R="${RESUME:+--resume}"
for arm in fixed agent survey; do
  tag=wide_$arm; [ $arm = agent ] && tag=wide_agent
  echo "== $arm start $(date +%H:%M)"
  "$PY" bench/run_wide.py $tag --arm $arm --workers 6 $R; echo "== $arm exit ${PIPESTATUS[0]} $(date +%H:%M)"
done
"$PY" bench/analyze_wide.py --agent wide_agent | tee bench/results/wide_analysis.txt
echo "all done $(date +%H:%M)"
