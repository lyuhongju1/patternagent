import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import table_criteria as tc  # noqa: E402
import table_plants as tp  # noqa: E402
import criteria as sc  # noqa: E402

from patternagent.adapters.sequence import SequenceAdapter  # noqa: E402
from patternagent.adapters.table import TableAdapter  # noqa: E402
from patternagent.agent.baseline import backbone_only  # noqa: E402


class Fake:
    def __init__(self, claims):
        self.claims, self.messages, self.kw = claims, self, None

    def create(self, **kw):
        self.kw = kw
        return NS(content=[NS(type="text", text=json.dumps({"claims": self.claims}))],
                  stop_reason="end_turn", model="fake", usage=None)


def C(kind, columns=(), on=(), keep=(), period=0):
    return {"kind": kind, "columns": list(columns), "on": list(on), "keep": list(keep),
            "period": period, "reason": "r"}


def test_table_claims_scored_like_findings():
    df, truth = tp.linear(0.3, np.random.default_rng(0))
    f = Fake([C("link", ["g3", "g1"]), C("row_order")])
    out = backbone_only(TableAdapter(), df, f)
    sc_ = tc.score_dataset("linear", truth, out["confirmed"])
    assert sc_["detected"] and sc_["false_claims"] == ["row_order"]
    assert f.kw["output_config"]["format"]["type"] == "json_schema"


def test_xor_grouping_and_false_link():
    df, truth = tp.xor(1.0, np.random.default_rng(0))
    out = backbone_only(TableAdapter(), df, Fake([
        C("grouping", on=["g1", "g2"], keep=["g3"]), C("link", ["g1", "g3"])]))
    s = tc.score_dataset("xor", truth, out["confirmed"])
    assert s["detected"] and s["false_claims"] == ["link"]


def test_sequence_period_claim():
    t = np.arange(4000)
    x = np.sin(2 * np.pi * t / 20) + np.random.default_rng(0).standard_normal(4000)
    out = backbone_only(SequenceAdapter(), x, Fake([C("period", period=40)]))
    s = sc.score_dataset("periodic", {"period": 20}, out["confirmed"])
    assert s["detected"]


def test_claim_mapping_by_meaning():
    def T(name, **p):
        return {"steps": [{"name": name, "params": p}]}

    def N(name, **p):
        return {"name": name, "params": p}
    link = frozenset(("a", "b"))
    assert tc.claim_of(T("sort_by", by=["a"], keep=["b"]), N("permute_column", col="a")) == ("link", link)
    assert tc.claim_of(T("sort_by", by=["a"], keep=["b"], bins=20), N("permute_columns", cols=["b"])) == ("link", link)
    assert tc.claim_of(T("sort_by", by=["a"], keep=["b"]), N("permute_all")) == ("link", link)
    assert tc.claim_of(T("sort_by", by=["a"], keep=["b"]), N("permute_rows"))[0] == "other"
    assert tc.claim_of(T("sort_by", by=["a", "b"], keep=["c"], bins=2), N("permute_column", col="c")) == \
        ("grouping", (frozenset("ab"), frozenset("c")))
    assert tc.claim_of(T("cluster", k=4, on=["a", "b"], keep=["c"]), N("permute_columns", cols=["a", "b"]))[0] == "grouping"
    assert tc.claim_of(T("cluster", k=4, on=["a", "b"], keep=["c"]), N("permute_columns", cols=["a", "c"]))[0] == "other"
    assert tc.claim_of(T("sort_by", by=["a"]), N("permute_column", col="a")) == ("depends", "a")
    assert tc.claim_of(T("identity"), N("permute_column", col="a")) == ("row_order", None)
