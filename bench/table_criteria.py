"""Benchmark criteria for the Table plants. Frozen before the first table benchmark run.

A confirmed finding is mapped to a claim by its (transform, null) pair:

    identity or select(cols) | any shuffle            -> "row_order"
    sort_by(by=[a]) keeping the rest | permute(a)     -> "depends"   (a is linked to the rest)
    sort_by(by=[a], keep=[b]) | permute(a or b)       -> "link"      (a and b are linked)
    sort_by(by, keep) or cluster(on, keep) | permute(one side)
                                                      -> "grouping"  (by/on is linked to keep)
    anything else                                     -> "other"     (always counted false)

"permute(...)" is any null that shuffles those columns away from the rest (permute_column,
permute_columns, or permute_all). Sort parameters such as bins do not change the claim.

A claim is true or false against the plant's truth (see table_plants.py):

    row_order       true iff truth.row_order
    depends a       true iff a belongs to some dependent set
    link {a, b}     true iff {a, b} is a dependent pair
    grouping        true iff some dependent set lies inside on+keep and meets both

Detection, per plant: a true claim of the target kind that touches the planted columns
(for "link": the planted pair itself; for "grouping": a dependent set that is the planted one).
"""
from __future__ import annotations

TARGET = {
    "noise_mixed": None, "noise_missing": None, "noise_lumpy": None,
    "linear": "link", "nonmono": "link", "catmean": "link",
    "groups": "grouping", "xor": "grouping", "drift": "row_order",
}


def _permuted(null: dict):
    """Columns a null permutes away from the rest: a set, "all", or None (breaks no link)."""
    nm, npar = null["name"], null.get("params") or {}
    if nm == "permute_all":
        return "all"
    if nm == "permute_column":
        return frozenset([npar.get("col")])
    if nm == "permute_columns":
        return frozenset(npar.get("cols") or [])
    return None


def claim_of(transform: dict, null: dict):
    """Map a test to the claim it asserts (change 2 in CRITERIA_TABLE: by meaning, so the
    variants an agent writes map like the survey's own tests)."""
    steps = transform["steps"]
    if len(steps) != 1:
        return "other", None
    t, tp = steps[0]["name"], steps[0]["params"]
    P = _permuted(null)
    if t in ("identity", "select"):  # row order of all columns, or of the selected ones
        return ("row_order", None) if null["name"] == "permute_rows" or P else ("other", None)
    if t not in ("sort_by", "cluster") or not P:
        return "other", None
    on = tp.get("by") if t == "sort_by" else tp.get("on")
    keep = tp.get("keep")
    if not on:
        return "other", None
    on = frozenset(on)
    if keep is None:  # sort by one column, keep the rest
        if t == "sort_by" and len(on) == 1 and (P == "all" or P == on):
            return "depends", next(iter(on))
        return "other", None
    keep = frozenset(keep)
    if P != "all":  # the null must separate the two sides
        if not ((P <= on and not P & keep) or (P <= keep and not P & on)):
            return "other", None
    if len(on) == 1 and len(keep) == 1:
        return "link", on | keep
    return "grouping", (on, keep)


def is_true(kind, arg, truth: dict) -> bool:
    sets = [frozenset(s) for s in truth["sets"]]
    if kind == "row_order":
        return bool(truth["row_order"])
    if kind == "depends":
        return any(arg in s for s in sets)
    if kind == "link":
        return arg in {frozenset(p) for p in truth["pairs"]}
    if kind == "grouping":
        on, keep = arg
        return any(s <= (on | keep) and s & on and s & keep for s in sets)
    return False


def _hits_planted(kind, arg, truth) -> bool:
    planted = frozenset(truth["planted"] or ())
    if kind == "link":
        return arg == planted
    if kind == "grouping":
        on, keep = arg
        return planted <= (on | keep) and bool(planted & on) and bool(planted & keep)
    return True


def score_dataset(plant: str, truth: dict, confirmed: list[dict]) -> dict:
    target = TARGET[plant]
    claims, false, detected = [], [], False
    for c in confirmed:
        kind, arg = claim_of(c["transform"], c["null"])
        ok = is_true(kind, arg, truth)
        claims.append(kind)
        if not ok:
            false.append(kind)
        elif kind == target and _hits_planted(kind, arg, truth):
            detected = True
    return {"detected": detected, "false_claims": sorted(set(false)), "any_false": bool(false),
            "claims": sorted(set(claims))}
