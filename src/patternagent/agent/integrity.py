"""Checks that keep numbers in the report traceable to tool output.

The model writes words; code writes numbers. A description may mention a number only if it
is part of the finding's own spec (a column name like g1, a period, a k, a bin count).
"""
from __future__ import annotations

import json
import re

_NUM = re.compile(r"(?<![A-Za-z_\d.])[-+]?\d+(?:[.,]\d+)?(?:e[-+]?\d+)?\s*%?", re.IGNORECASE)
_STAT = re.compile(r"\b(p|z|sigma|σ)\s*[=<>≈~]", re.IGNORECASE)


def allowed_numbers(*specs: dict) -> set[str]:
    """Every number that appears in the given spec dicts (fitted state excluded)."""
    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if not str(k).startswith("_")}
        if isinstance(o, list):
            return [strip(v) for v in o]
        return o
    text = " ".join(json.dumps(strip(s)) for s in specs)
    return {m.group(0).strip().lstrip("+") for m in re.finditer(r"\d+(?:\.\d+)?", text)}


def check_text(text: str, allowed: set[str]) -> list[str]:
    """Problems with `text`, empty if it is clean."""
    problems = []
    if _STAT.search(text):
        problems.append("states a statistic (p=, z=, ...); numbers are added by code")
    for m in _NUM.finditer(text):
        tok = m.group(0).strip()
        bare = tok.rstrip("%").strip().lstrip("+-").replace(",", "")
        if tok.endswith("%") or bare not in allowed:
            problems.append(f"contains the number {tok!r}, which is not part of the spec")
    return problems
