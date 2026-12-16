"""Claim criteria for the wide-table benchmark (bench/WIDE_PLAN.md).

Compression tests map to claims exactly as in the frozen table criteria
(bench/table_criteria.py, `claim_of`). Dependence tests map by meaning, the same way:

    x = [__row__]                -> "row_order"
    x = [a]   (one column), y = b -> "link"      {a, b}
    x = [a, b, ...], y = c        -> "grouping"  (on = x, keep = {c})

Truth, detection ("frozen": a true claim of the plant's target kind that hits the planted
columns) and the "loose" variant (for grouping targets, also a true link inside the planted
set) are as in the six-column benchmark. Background links are true structure: a claim about
them is never false and never a detection.
"""
from __future__ import annotations

from table_criteria import TARGET, _hits_planted, claim_of, is_true  # noqa: F401

ROW = "__row__"


def claim_of_spec(spec: dict):
    if spec.get("type") == "dependence":
        x, y = list(spec["x"]), spec["y"]
        if x == [ROW]:
            return "row_order", None
        if len(x) == 1:
            return "link", frozenset([x[0], y])
        return "grouping", (frozenset(x), frozenset([y]))
    return claim_of(spec["transform"], spec["null"])


def score_dataset(plant: str, truth: dict, confirmed_specs: list[dict]) -> dict:
    target = TARGET[plant]
    planted = frozenset(truth["planted"] or ())
    pairs = {frozenset(p) for p in truth["pairs"]}
    claims, false, detected, loose = [], [], False, False
    for spec in confirmed_specs:
        kind, arg = claim_of_spec(spec)
        ok = is_true(kind, arg, truth)
        claims.append(kind)
        if not ok:
            false.append(kind)
            continue
        if kind == target and _hits_planted(kind, arg, truth):
            detected = True
        if target == "grouping" and kind == "link" and arg <= planted and arg in pairs:
            loose = True
    return {"detected": detected, "detected_loose": detected or loose,
            "false_claims": sorted(set(false)), "any_false": bool(false),
            "claims": sorted(set(claims))}
