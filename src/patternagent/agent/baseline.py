"""Backbone-only baseline: the model sees the same data description the agent sees in
scoping, has no tools, and states its claims in a fixed format. Each claim is written as
the (transform, null) pair that would test it, so the benchmark scores it with the same
criteria as confirmed agent findings. This measures what the tools add over a guess."""
from __future__ import annotations

import json

from ..core.split import make_split
from .trace import Trace

KINDS = {
    "table": {
        "row_order": "values change along the row order",
        "depends": "column `columns[0]` is linked to the other columns",
        "link": "columns `columns[0]` and `columns[1]` are linked",
        "grouping": "rows form groups: columns `on` are linked to columns `keep`",
    },
    "sequence": {
        "order": "the order of values carries structure",
        "nonlinear": "there is structure beyond the values and the spectrum",
        "coarse": "block averages differ more than chance (level shifts)",
        "period": "a periodicity at `period` samples",
    },
}


def _schema(shape: str) -> dict:
    return {"type": "object", "additionalProperties": False, "required": ["claims"],
            "properties": {"claims": {"type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "required": ["kind", "columns", "on", "keep", "period", "reason"],
                "properties": {
                    "kind": {"type": "string", "enum": sorted(KINDS[shape])},
                    "columns": {"type": "array", "items": {"type": "string"}},
                    "on": {"type": "array", "items": {"type": "string"}},
                    "keep": {"type": "array", "items": {"type": "string"}},
                    "period": {"type": "integer"},
                    "reason": {"type": "string"}}}}}}


def claim_to_test(shape: str, c: dict) -> dict:
    """The (transform, null) pair that tests a claim, in the survey summary's form."""
    def T(name, **p):
        return {"steps": [{"name": name, "params": p}]}

    def N(name, **p):
        return {"name": name, "params": p}
    k = c["kind"]
    if shape == "table":
        cols = c.get("columns") or []
        if k == "row_order":
            t, n = T("identity"), N("permute_rows")
        elif k == "depends" and len(cols) >= 1:
            t, n = T("sort_by", by=[cols[0]]), N("permute_column", col=cols[0])
        elif k == "link" and len(cols) >= 2:
            t, n = T("sort_by", by=[cols[0]], keep=[cols[1]]), N("permute_column", col=cols[0])
        elif k == "grouping" and c.get("on") and c.get("keep"):
            t, n = T("cluster", k=2, on=c["on"], keep=c["keep"]), N("permute_columns", cols=c["on"])
        else:
            t, n = T("malformed_claim"), N("none")
    else:
        if k == "order":
            t, n = T("identity"), N("permute")
        elif k == "nonlinear":
            t, n = T("identity"), N("aaft")
        elif k == "coarse":
            t, n = T("block_mean", scale=8), N("block_permute", block=8)
        elif k == "period" and c.get("period", 0) > 1:
            t, n = T("fold", period=c["period"]), N("cycle_rotate", period=c["period"])
        else:
            t, n = T("malformed_claim"), N("none")
    return {"transform": t, "null": n, "heldout_z": 0.0}


def backbone_only(adapter, data, client, model: str = "claude-sonnet-5-5",
                  effort: str = "medium", heldout_frac: float = 0.3, seed: int = 0,
                  trace_path=None) -> dict:
    explore, _, _ = make_split(adapter, data, heldout_frac, seed)
    kinds = "\n".join(f"- {k}: {v}" for k, v in KINDS[adapter.shape].items())
    prompt = (
        "Below is a description of a dataset. Without running any analysis, list the "
        "patterns you believe are present. Claim only what you think is really there; a "
        "false claim counts against you, and an empty list is a valid answer.\n\n"
        f"Claim kinds:\n{kinds}\n\nFill unused fields with an empty list or 0.\n\n"
        f"Data description:\n{json.dumps(adapter.describe(explore), default=str)}")
    resp = client.messages.create(
        model=model, max_tokens=16000, thinking={"type": "adaptive"},
        output_config={"effort": effort,
                       "format": {"type": "json_schema", "schema": _schema(adapter.shape)}},
        messages=[{"role": "user", "content": prompt}])
    tr = Trace(trace_path)
    tr.log("api_call", phase="backbone_only", model_requested=model,
           model_returned=getattr(resp, "model", None), stop_reason=resp.stop_reason,
           usage=getattr(resp, "usage", None), prompt=prompt,
           content=[getattr(b, "text", None) for b in resp.content])
    if resp.stop_reason != "end_turn":
        raise RuntimeError(f"backbone-only call ended with {resp.stop_reason}")
    text = next(b.text for b in resp.content if getattr(b, "type", None) == "text")
    claims = json.loads(text)["claims"]
    return {"model": model, "claims": claims,
            "confirmed": [claim_to_test(adapter.shape, c) for c in claims]}
