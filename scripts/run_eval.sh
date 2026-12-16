#!/usr/bin/env bash
# Step-7 evaluation (bench/EVAL_PLAN.md, tag eval-v1). Rerun to resume after a stop.
set -e
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
if [ -x .venv/Scripts/python.exe ]; then P=.venv/Scripts/python.exe; else P=.venv/bin/python; fi
W=${WORKERS:-2}
run() {  # tag arm
  local extra=""
  [ -f "bench/results/$1/results.jsonl" ] && extra="--resume"
  $P bench/run_agent_bench.py "$1" --shape table --arm "$2" --rep-start 3 --reps 10 \
     --noise-start 6 --noise-reps 40 --workers "$W" $extra 2>&1 | tail -2
  [ "${PIPESTATUS[0]}" -eq 0 ] || echo "ARM $1 FAILED (see above); continuing with the next arm"
}
run eval_backbone_r1 backbone
run eval_agent_r1 agent
run eval_placebo_r1 placebo
run eval_agent_r2 agent
run eval_agent_r3 agent
$P bench/analyze_eval.py
