#!/usr/bin/env bash
# Real-data run (bench/REAL_PLAN.md).
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
echo "start $(date +%H:%M)"
"$PY" bench/run_real.py real_v1 --workers "${WORKERS:-2}" --repeats 3
echo "end $(date +%H:%M)"
