"""Benchmark criteria for the Sequence plants. Frozen before the first benchmark run.

A confirmed finding is mapped to a claim by its (transform, null) pair:

    identity | permute                    -> "order"      (any order structure)
    identity | aaft                       -> "nonlinear"  (structure beyond values + spectrum)
    block_mean(s) | block_permute(s)      -> "coarse"     (structure between blocks)
    fold(p) | cycle_rotate(p)             -> "period"     (phase-locked periodicity at p)
    anything else                         -> "other"

The reported period is the p of the confirmed period claim with the largest held-out z.

Per plant, a claim kind is the target, allowed (true but not the planted thing), or false.
"""
from __future__ import annotations

TRUTH = {
    #            target       allowed
    "noise_gauss": (None,        set()),
    "noise_t3":    (None,        set()),
    "noise_ints":  (None,        set()),
    "periodic":    ("period",    {"order", "coarse"}),
    "ar1":         ("order",     {"coarse"}),
    "arch1":       ("nonlinear", {"order", "coarse"}),
    "levels":      ("coarse",    {"order", "nonlinear"}),
}


def claim_of(transform: dict, null: dict) -> tuple[str, int | None]:
    steps = transform["steps"]
    if len(steps) != 1:
        return "other", None
    t, tp = steps[0]["name"], steps[0]["params"]
    nm, npar = null["name"], null["params"]
    if t == "identity" and nm == "permute":
        return "order", None
    if t == "identity" and nm == "aaft":
        return "nonlinear", None
    if t == "block_mean" and nm == "block_permute" and tp.get("scale") == npar.get("block"):
        return "coarse", None
    if t == "fold" and nm == "cycle_rotate" and tp.get("period") == npar.get("period"):
        return "period", int(tp["period"])
    return "other", None


def score_dataset(plant: str, truth: dict, confirmed: list[dict]) -> dict:
    """confirmed: survey summary entries (transform, null, heldout_z).

    detected: the target claim is confirmed; for "period", the reported period must be a
      multiple of the planted one.
    false_claims: confirmed claim kinds that are neither target nor allowed, plus
      "wrong_period" when a period is reported that is not a multiple of the planted one,
      plus any "other".
    """
    target, allowed = TRUTH[plant]
    kinds: dict[str, list] = {}
    for c in confirmed:
        k, p = claim_of(c["transform"], c["null"])
        kinds.setdefault(k, []).append((c["heldout_z"], p))
    false = sorted(k for k in kinds if k != target and k not in allowed)
    reported_period = None
    if "period" in kinds:
        reported_period = max(kinds["period"])[1]
    detected = target is not None and target in kinds
    if target == "period" and detected:
        ok = reported_period % truth["period"] == 0
        detected = ok
        if not ok:
            false.append("wrong_period")
    return {"detected": bool(detected), "false_claims": false, "any_false": bool(false),
            "claims": sorted(kinds), "reported_period": reported_period}
