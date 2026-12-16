#!/usr/bin/env bash
# WP3 adversarial run (bench/WP3_PLAN.md).
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
echo "start $(date +%H:%M)"
"$PY" bench/wp3_adversary.py --workers "${WORKERS:-6}"
echo "end $(date +%H:%M)"
