"""List tool errors that agent runs hit, grouped by message, most frequent first.
Repeated errors are usually plumbing (a bad schema, a confusing description), not reasoning.

    python scripts/stuck_report.py RUN_DIR_OR_BENCH_DIR [--top 20]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def norm(msg: str) -> str:
    """Collapse ids and numbers so the same error groups together."""
    msg = re.sub(r"\b[SF]\d+\b", "<id>", msg)
    return re.sub(r"\d+(\.\d+)?", "<n>", msg)[:200]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    traces = sorted(Path(a.path).rglob("trace.jsonl"))
    errs, where = Counter(), defaultdict(set)
    n_tool = 0
    for tr in traces:
        for line in tr.open(encoding="utf-8"):
            e = json.loads(line)
            if e["kind"] != "tool":
                continue
            n_tool += 1
            if e["is_error"]:
                k = f"{e['phase']:9s} {e['name']:16s} {norm(e['output'])}"
                errs[k] += 1
                where[k].add(tr.parent.name)
    print(f"{len(traces)} traces, {n_tool} tool calls, {sum(errs.values())} errors")
    for k, c in errs.most_common(a.top):
        print(f"{c:5d}  in {len(where[k]):3d} runs  {k}")


if __name__ == "__main__":
    main()
