"""End-to-end agent loop with a scripted stand-in for the model (no API calls)."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from patternagent.adapters.table import TableAdapter
from patternagent.agent.integrity import allowed_numbers, check_text
from patternagent.agent.loop import AgentConfig, run_agent


def xor_table(n=1500, s=1.5, seed=0):
    g = np.random.default_rng(seed)
    a, b = g.standard_normal(n), g.standard_normal(n)
    return pd.DataFrame({"a": a, "b": b, "c": s * np.sign(a) * np.sign(b) + g.standard_normal(n),
                         "d": g.integers(0, 4, n)})


def tool(name, **inp):
    return NS(type="tool_use", id=f"tu_{name}_{np.random.randint(1e9)}", name=name, input=inp)


class FakeClient:
    """Calls policy(prompt_text, messages) -> list of content blocks."""

    def __init__(self, policy):
        self.policy, self.requests = policy, []
        self.messages = self

    def create(self, **kw):
        self.requests.append(kw)
        last = kw["messages"][-1]["content"]
        texts = [b["text"] for b in last if isinstance(b, dict) and b.get("type") == "text"]
        blocks = self.policy(texts[-1] if texts else "", kw["messages"])
        stop = "tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn"
        return NS(content=blocks, stop_reason=stop, model="fake-model", usage=None)


def scripted(describe_text="Rows where a and b have the same sign have larger c."):
    state = {"focused_done": False}

    def policy(prompt, messages):
        if prompt.startswith("Phase 1"):
            return [tool("end_phase", hypothesis="Expect links between numeric columns.")]
        if prompt.startswith("Phase 2"):
            return [tool("end_phase", hypothesis="No pair is linked; test a joint effect.")]
        if prompt.startswith("Phase 3"):
            state["focused_done"] = True
            return [tool("run_test", transform=[{"name": "sort_by", "params":
                         {"by": ["a", "b"], "keep": ["c"], "bins": 2}}],
                         null={"name": "permute_column", "params": {"col": "c"}},
                         rationale="c may depend on a and b jointly")]
        if state["focused_done"] and not prompt:  # tool results came back in phase 3
            state["focused_done"] = False
            return [tool("end_phase", hypothesis="c depends on a and b together.")]
        if "Phase 5" in prompt:
            ids = [json.loads(l)["id"] for l in prompt.splitlines()
                   if l.startswith("{") and json.loads(l).get("confirmed")]
            return [tool("describe_finding", result_id=i, description=describe_text)
                    for i in ids] + [tool("end_phase", hypothesis="A joint effect of a and b on c.")]
        return [tool("end_phase", hypothesis="done")]
    return policy


CFG = dict(n_shuffles=16, focused_budget=5)


def test_end_to_end_finds_joint_effect(tmp_path):
    client = FakeClient(scripted())
    rep = run_agent(TableAdapter(), xor_table(), client, AgentConfig(**CFG), tmp_path / "run")
    tests = [f["test"] for f in rep["confirmed"]]
    assert any("by=['a', 'b']" in t for t in tests), rep
    joint = next(f for f in rep["confirmed"] if "by=['a', 'b']" in f["test"])
    assert joint["origin"] == "focused" and joint["description"]
    assert rep["n_focused"] == 1 and rep["n_tests"] == rep["n_survey"] + 1
    # pairwise links are independent in xor and must not be confirmed
    assert not any("by=['a'], keep=['c']" in t or "by=['b'], keep=['c']" in t for t in tests)
    for f in ("trace.jsonl", "ledger.jsonl", "report.json", "report.md", "split_lock.json"):
        assert (tmp_path / "run" / f).exists()
    kinds = [json.loads(l)["kind"] for l in (tmp_path / "run" / "trace.jsonl").open()]
    assert kinds.count("phase_end") == 4 and "confirmation" in kinds
    # same system prompt and tools on every call (cache-stable prefix)
    assert len({json.dumps(r["tools"]) + r["system"] for r in client.requests}) == 1


def test_number_in_description_rejected_then_loop_fails_loudly(tmp_path):
    client = FakeClient(scripted("c is larger by 1.4 when signs agree"))
    with pytest.raises(RuntimeError, match="exceeded|without calling end_phase"):
        run_agent(TableAdapter(), xor_table(), client,
                  AgentConfig(**CFG, max_turns_per_phase=3), tmp_path / "run")
    errs = [json.loads(l) for l in (tmp_path / "run" / "trace.jsonl").open()]
    assert any(e["kind"] == "tool" and e["is_error"] and "1.4" in e["output"] for e in errs)


def test_stopping_without_end_phase_fails_loudly():
    client = FakeClient(lambda p, m: [NS(type="text", text="I think there is a trend.")])
    with pytest.raises(RuntimeError, match="without calling end_phase"):
        run_agent(TableAdapter(), xor_table(600), client, AgentConfig(**CFG))


def test_run_test_outside_focused_phase_is_rejected():
    calls = {"n": 0}
    got = []

    def policy(prompt, messages):
        calls["n"] += 1
        if calls["n"] == 2:
            got.append(dict(messages[-1]["content"][0]))
        if calls["n"] == 1:
            return [tool("run_test", transform=[{"name": "identity"}],
                         null={"name": "permute_rows"}, rationale="x")]
        return [tool("end_phase", hypothesis="ok")]
    client = FakeClient(policy)
    run_agent(TableAdapter(), xor_table(600), client, AgentConfig(**CFG))
    first_result = got[0]
    assert first_result["is_error"] and "only in the focused" in first_result["content"]


def test_placebo_hides_real_scores():
    seen = []

    def policy(prompt, messages):
        if prompt.startswith("Phase 2"):
            seen.extend(json.loads(l) for l in prompt.splitlines() if l.startswith('{"id"'))
        return [tool("end_phase", hypothesis="ok")]
    run_agent(TableAdapter(), xor_table(600), FakeClient(policy), AgentConfig(**CFG, placebo=True))
    real = run_agent(TableAdapter(), xor_table(600), FakeClient(scripted()), AgentConfig(**CFG))
    assert seen and real["n_survey"] == len(seen)
    assert len({v["z"] for v in seen}) == len(seen)  # random draws, not the real scores


def test_integrity_numbers():
    ok = allowed_numbers({"steps": [{"name": "fold", "params": {"period": 12, "_c": [3.5]}}]})
    assert check_text("folding at period 12 lines up the cycle", ok) == []
    assert check_text("column g1 depends on g3", set()) == []
    assert check_text("saves 30 bits", ok)
    assert check_text("p < 0.001", ok)
    assert check_text("about 12% of rows", ok)


def test_missing_tool_field_is_an_error_not_a_crash():
    calls = {"n": 0}

    def policy(prompt, messages):
        calls["n"] += 1
        if calls["n"] == 1:
            return [tool("end_phase")]  # no hypothesis
        if calls["n"] == 2:  # still scoping: numbers are allowed in phase hypotheses
            return [tool("end_phase", hypothesis="scoping with 6 columns is fine")]
        return [tool("end_phase", hypothesis="done")]
    rep = run_agent(TableAdapter(), xor_table(600), FakeClient(policy), AgentConfig(**CFG))
    assert rep["hypotheses"]["scoping"].startswith("scoping")
