"""The agent loop: scoping -> survey -> focused search -> confirmation -> report.

Code owns every number and every statistical decision. The model reads the data description
and test results, chooses follow-up tests in the focused search, writes a short hypothesis at
the end of each phase, and describes the confirmed findings in words.

Candidates for confirmation are chosen by a fixed rule, not by the model: every test run on
the exploration part (survey and focused search together) that saves bits with
p < alpha / (number of tests run). They are then re-tested, frozen, on the held-out part.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..core.confirm import Confirmation, confirm
from ..core.ledger import Ledger
from ..core.null import TestResult, evaluate, p_value
from ..core.spec import NullSpec, Step, TransformSpec, data_hash
from ..core.split import make_split
from .integrity import allowed_numbers, check_text
from .trace import Trace

PHASES = ["scoping", "survey", "focused", "confirmation", "report"]

TOOLS = [
    {
        "name": "run_test",
        "description": (
            "Run one test on the exploration part: apply the transform chain to the data and "
            "to shuffles drawn from the null model, compress each, and compare. Returns the "
            "bits saved against the shuffles, z, and p. Every call is counted in the "
            "multiple-testing correction applied to all tests. Available only in the focused "
            "search phase."),
        "input_schema": {
            "type": "object",
            "properties": {
                "transform": {
                    "type": "array", "minItems": 1,
                    "description": "Transform chain, applied in order.",
                    "items": {"type": "object",
                              "properties": {"name": {"type": "string"},
                                             "params": {"type": "object"}},
                              "required": ["name"]}},
                "null": {"type": "object",
                         "properties": {"name": {"type": "string"},
                                        "params": {"type": "object"}},
                         "required": ["name"]},
                "rationale": {"type": "string",
                              "description": "What this test checks, in one sentence."},
            },
            "required": ["transform", "null", "rationale"],
        },
    },
    {
        "name": "describe_finding",
        "description": (
            "Attach a plain-words description to a confirmed finding (by its result id). The "
            "description may not contain statistics or numbers other than those in the "
            "finding's own spec; the report adds the numbers. Available only in the report "
            "phase."),
        "input_schema": {
            "type": "object",
            "properties": {"result_id": {"type": "string"},
                           "description": {"type": "string"}},
            "required": ["result_id", "description"],
        },
    },
    {
        "name": "end_phase",
        "description": (
            "End the current phase with a short written hypothesis (or, in the report phase, "
            "a summary). The report-phase summary may not contain statistics or numbers."),
        "input_schema": {
            "type": "object",
            "properties": {"hypothesis": {"type": "string"}},
            "required": ["hypothesis"],
        },
    },
]


class ToolError(Exception):
    """A tool call the model can fix; returned to it as an error result."""


@dataclass
class AgentConfig:
    model: str = "claude-sonnet-5-5"
    effort: str = "medium"
    max_tokens: int = 16000
    alpha: float = 0.01
    n_shuffles: int = 64
    heldout_frac: float = 0.3
    seed: int = 0
    focused_budget: int = 20       # most tests the model may run in the focused search
    max_turns_per_phase: int = 40
    max_nudges: int = 2            # reminders when the model stops without end_phase
    placebo: bool = False          # model sees random numbers instead of real scores
    exact_confirm: bool = False    # finite-sample valid held-out p-values;
                                   # off for the frozen eval-v1 / compare-v2 runs


@dataclass
class Session:
    adapter: Any
    explore: Any
    heldout: Any
    lock: Any
    cfg: AgentConfig
    ledger: Ledger
    trace: Trace
    results: dict[str, TestResult] = field(default_factory=dict)
    origin: dict[str, str] = field(default_factory=dict)       # id -> survey | focused
    rationale: dict[str, str] = field(default_factory=dict)
    hypotheses: dict[str, str] = field(default_factory=dict)
    descriptions: dict[str, str] = field(default_factory=dict)
    confirmations: list[Confirmation] = field(default_factory=list)
    conf_ids: list[str] = field(default_factory=list)
    phase: str = "scoping"
    _placebo_rng: Any = None

    # ---- what the model is shown ---------------------------------------------------------
    def view(self, rid: str, r: TestResult) -> dict:
        p, bits, z = p_value(r), r.bits_saved, r.z
        if self.cfg.placebo:
            g = self._placebo_rng
            z = float(g.normal(0, 2))
            bits = float(z * max(r.null_sd, 1.0))
            p = float(min(1.0, 10 ** -abs(g.normal(0, 3))))
        return {"id": rid, "test": f"{r.transform_label} | {r.null_label}",
                "bits_saved": round(bits, 1), "z": round(z, 2), "p": float(f"{p:.3g}")}

    # ---- tests ---------------------------------------------------------------------------
    def add(self, r: TestResult, origin: str, rationale: str = "") -> str:
        rid = f"{'S' if origin == 'survey' else 'F'}{len(self.results) + 1}"
        self.results[rid] = r
        self.origin[rid] = origin
        self.rationale[rid] = rationale
        return rid

    def threshold(self) -> float:
        return self.cfg.alpha / max(1, len(self.results))

    def run_test(self, inp: dict) -> dict:
        if self.phase != "focused":
            raise ToolError(f"run_test is available only in the focused search phase; "
                            f"the current phase is {self.phase}")
        used = sum(1 for o in self.origin.values() if o == "focused")
        if used >= self.cfg.focused_budget:
            raise ToolError(f"the focused-search budget of {self.cfg.focused_budget} tests "
                            "is used up; end the phase")
        try:
            steps = tuple(Step(s["name"], dict(s.get("params") or {})) for s in inp["transform"])
            tspec = TransformSpec(steps)
            nspec = NullSpec(inp["null"]["name"], dict(inp["null"].get("params") or {}))
            for s in steps:
                if any(str(k).startswith("_") for k in s.params):
                    raise ValueError("parameters starting with '_' are fitted state and "
                                     "cannot be set")
            r = evaluate(self.adapter, tspec, nspec, self.explore, n=self.cfg.n_shuffles,
                         seed=self.cfg.seed, ledger=self.ledger, stage="focused")
        except (ValueError, KeyError, TypeError) as e:
            raise ToolError(f"{type(e).__name__}: {e}") from None
        rid = self.add(r, "focused", inp.get("rationale", ""))
        out = self.view(rid, r)
        out.update(tests_run_total=len(self.results),
                   focused_tests_left=self.cfg.focused_budget - used - 1)
        return out

    def describe_finding(self, inp: dict) -> dict:
        if self.phase != "report":
            raise ToolError("describe_finding is available only in the report phase")
        rid = inp["result_id"]
        confirmed = {i for i, c in zip(self.conf_ids, self.confirmations) if c.confirmed}
        if rid not in confirmed:
            raise ToolError(f"{rid} is not a confirmed finding; confirmed: {sorted(confirmed)}")
        r = self.results[rid]
        bad = check_text(inp["description"], allowed_numbers(r.transform, r.null))
        if bad:
            raise ToolError("description rejected: " + "; ".join(bad))
        self.descriptions[rid] = inp["description"]
        return {"ok": True, "described": sorted(self.descriptions),
                "still_to_describe": sorted(confirmed - set(self.descriptions))}

    def end_phase(self, inp: dict) -> dict:
        text = inp["hypothesis"]
        if self.phase == "report":  # the summary goes into the report: no hand-written numbers
            bad = check_text(text, set())
            if bad:
                raise ToolError("summary rejected: " + "; ".join(bad))
            confirmed = {i for i, c in zip(self.conf_ids, self.confirmations) if c.confirmed}
            missing = sorted(confirmed - set(self.descriptions))
            if missing:
                raise ToolError(f"describe every confirmed finding first; missing: {missing}")
        self.hypotheses[self.phase] = text
        return {"ok": True, "phase_ended": self.phase}


# ---- prompts -----------------------------------------------------------------------------

def _catalog(adapter) -> str:
    t = "\n".join(f"- {n}: {x.doc}" for n, x in adapter.transforms.items())
    nl = "\n".join(f"- {n}: {x.doc}" for n, x in adapter.nulls.items())
    return f"Transforms:\n{t}\n\nNull models (shuffles):\n{nl}"


def system_prompt(adapter, cfg: AgentConfig) -> str:
    return f"""You are looking for real patterns in a dataset you have not seen before.

A pattern here is a transform of the data that makes it compress better than the same
transform applied to shuffled copies of the data. Which shuffle is used decides what the
test asks: a shuffle that keeps some structure tests only for structure beyond it.

The run has five phases: scoping, survey, focused search, confirmation, report. Code runs the
tests, computes every number, and decides which results are confirmed: a result goes to
confirmation if it saves bits with p below {cfg.alpha} divided by the total number of tests
run in exploration, and is confirmed only if it holds again on a held-out part of the data
that nothing has looked at. Every test you run therefore raises the bar for all others.

Your part: judge what the data's structure is likely to be, choose follow-up tests in the
focused search that the fixed survey does not cover, and explain confirmed findings in plain
words. Never state a number you did not get from a tool. End every phase with end_phase.
The finding descriptions and the final summary go into the report, where code adds every
number: write them without numbers or statistics.

The data has shape "{adapter.shape}". Operations available:

{_catalog(adapter)}
"""


def _survey_table(sess: Session) -> str:
    rows = [sess.view(i, r) for i, r in sess.results.items() if sess.origin[i] == "survey"]
    rows.sort(key=lambda v: v["p"])
    return "\n".join(json.dumps(v) for v in rows)


def _confirm_table(sess: Session) -> str:
    out = []
    for rid, c in zip(sess.conf_ids, sess.confirmations):
        v = sess.view(rid, c.heldout)
        out.append(json.dumps({"id": rid, "test": v["test"], "confirmed": c.confirmed,
                               "heldout_bits_saved": v["bits_saved"], "heldout_p": v["p"]}))
    return "\n".join(out) or "(no candidates)"


# ---- loop --------------------------------------------------------------------------------

def _blocks(content) -> list[dict]:
    out = []
    for b in content:
        t = getattr(b, "type", None)
        if t == "text":
            out.append({"type": "text", "text": b.text})
        elif t == "tool_use":
            out.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
        else:
            out.append({"type": t})
    return out


class Runner:
    def __init__(self, client, sess: Session, system: str, tools: list[dict] | None = None):
        self.client, self.sess, self.system = client, sess, system
        self.tools = TOOLS if tools is None else tools
        self.messages: list[dict] = []
        self.pending: list[dict] = []   # tool results waiting to be sent with the next turn
        self.calls = 0

    def _call(self):
        cfg = self.sess.cfg
        resp = self.client.messages.create(
            model=cfg.model, max_tokens=cfg.max_tokens, system=self.system, tools=self.tools,
            messages=self.messages, thinking={"type": "adaptive"},
            output_config={"effort": cfg.effort}, cache_control={"type": "ephemeral"})
        self.calls += 1
        self.sess.trace.log("api_call", phase=self.sess.phase, model_requested=cfg.model,
                            model_returned=getattr(resp, "model", None),
                            stop_reason=resp.stop_reason, usage=getattr(resp, "usage", None),
                            request_id=getattr(resp, "_request_id", None),
                            content=_blocks(resp.content))
        if resp.stop_reason == "refusal":
            raise RuntimeError(f"model refused in phase {self.sess.phase}: "
                               f"{getattr(resp, 'stop_details', None)}")
        if resp.stop_reason == "max_tokens":
            raise RuntimeError(f"model output hit max_tokens in phase {self.sess.phase}")
        return resp

    def _dispatch(self, name: str, inp: dict) -> tuple[str, bool]:
        fn = getattr(self.sess, name) if name in {t["name"] for t in self.tools} else None
        try:
            if fn is None:
                raise ToolError(f"unknown tool {name!r}")
            if not isinstance(inp, dict):
                raise ToolError("tool input must be an object")
            out, err = json.dumps(fn(inp)), False
        except ToolError as e:
            out, err = f"Error: {e}", True
        except KeyError as e:  # a required field is missing
            out, err = f"Error: missing required field {e} for {name}", True
        self.sess.trace.log("tool", phase=self.sess.phase, name=name, input=inp, output=out,
                            is_error=err)
        return out, err

    def phase(self, name: str, prompt: str) -> None:
        sess = self.sess
        sess.phase = name
        sess.trace.log("phase_start", phase=name, prompt=prompt)
        self.messages.append({"role": "user",
                              "content": self.pending + [{"type": "text", "text": prompt}]})
        self.pending = []
        nudges = 0
        for _ in range(sess.cfg.max_turns_per_phase):
            resp = self._call()
            self.messages.append({"role": "assistant", "content": resp.content})
            uses = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
            if not uses:
                if nudges >= sess.cfg.max_nudges:
                    raise RuntimeError(f"model stopped {nudges + 1} times in phase {name} "
                                       "without calling end_phase")
                nudges += 1
                self.messages.append({"role": "user", "content": [{"type": "text", "text":
                    f"The {name} phase is still open. Call end_phase with your hypothesis "
                    "when you are done."}]})
                continue
            results, ended = [], False
            for b in uses:
                out, err = self._dispatch(b.name, b.input)
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": out,
                                **({"is_error": True} if err else {})})
                ended |= b.name == "end_phase" and not err
            if ended:
                self.pending = results
                sess.trace.log("phase_end", phase=name, hypothesis=sess.hypotheses.get(name))
                return
            self.messages.append({"role": "user", "content": results})
        raise RuntimeError(f"phase {name} exceeded {sess.cfg.max_turns_per_phase} turns")


def run_agent(adapter, data, client, cfg: AgentConfig | None = None,
              run_dir: str | Path | None = None) -> dict:
    cfg = cfg or AgentConfig()
    rd = Path(run_dir) if run_dir else None
    if rd:
        rd.mkdir(parents=True, exist_ok=False)
    explore, heldout, lock = make_split(adapter, data, cfg.heldout_frac, cfg.seed)
    if rd:
        lock.save(rd / "split_lock.json")
    sess = Session(adapter, explore, heldout, lock, cfg,
                   Ledger(rd / "ledger.jsonl" if rd else None),
                   Trace(rd / "trace.jsonl" if rd else None),
                   _placebo_rng=np.random.default_rng([cfg.seed, 7]))
    sess.trace.log("run_start", config=vars(cfg), data_hash=data_hash(data),
                   lock=vars(lock), shape=adapter.shape)
    runner = Runner(client, sess, system_prompt(adapter, cfg))

    # 1. scoping
    desc = adapter.describe(explore)
    runner.phase("scoping", "Phase 1, scoping. The data has been split; you see only the "
                 "exploration part. Its description:\n" + json.dumps(desc, default=str) +
                 "\n\nState what structure you expect and what you would look for, then "
                 "call end_phase.")

    # 2. survey (fixed battery, no model choices)
    for t, nl in adapter.survey(explore, n_min=len(heldout)):
        r = evaluate(adapter, t, nl, explore, n=cfg.n_shuffles, seed=cfg.seed,
                     ledger=sess.ledger, stage="survey")
        sess.add(r, "survey")
    runner.phase("survey", "Phase 2, survey. The fixed battery was run on the exploration "
                 f"part ({len(sess.results)} tests). Results, most significant first:\n"
                 + _survey_table(sess) + "\n\nInterpret them and call end_phase with the "
                 "hypothesis the focused search should test.")

    # 3. focused search
    runner.phase("focused", f"Phase 3, focused search. You may run up to "
                 f"{cfg.focused_budget} tests with run_test. Aim at structure the survey "
                 "cannot see, or that would explain what it found. Each test raises the "
                 "threshold for all tests. Call end_phase when done.")

    # 4. confirmation (code only)
    sess.phase = "confirmation"
    thr = sess.threshold()
    cand_ids = [i for i, r in sess.results.items() if r.bits_saved > 0 and p_value(r) < thr]
    sess.conf_ids = cand_ids
    sess.confirmations = confirm(adapter, [sess.results[i] for i in cand_ids], heldout, lock,
                                 alpha=cfg.alpha, n=cfg.n_shuffles, seed=cfg.seed + 1,
                                 ledger=sess.ledger, exact=cfg.exact_confirm)
    sess.trace.log("confirmation", threshold=thr, n_tests=len(sess.results),
                   candidates=cand_ids,
                   confirmed=[i for i, c in zip(cand_ids, sess.confirmations) if c.confirmed])

    # 5. report
    n_conf = sum(c.confirmed for c in sess.confirmations)
    runner.phase("report", "Phase 4, confirmation, was run by code. Candidates and their "
                 "held-out results:\n" + _confirm_table(sess) + "\n\nPhase 5, report. "
                 + (f"Describe each of the {n_conf} confirmed findings with describe_finding, "
                    if n_conf else "Nothing was confirmed. ")
                 + "then call end_phase with a short summary of what the data shows and "
                 "what it does not.")

    report = build_report(sess, thr, runner.calls)
    if rd:
        (rd / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (rd / "report.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def build_report(sess: Session, threshold: float, api_calls: int) -> dict:
    """Every number here is read from a TestResult that evaluate() produced."""
    found, failed = [], []
    for rid, c in zip(sess.conf_ids, sess.confirmations):
        e = {"id": rid, "origin": sess.origin[rid], "test": f"{c.candidate.transform_label} | "
             f"{c.candidate.null_label}", "transform": c.candidate.transform,
             "null": c.candidate.null, "explore_p": p_value(c.candidate),
             "explore_bits_saved": c.candidate.bits_saved, "heldout_p": p_value(c.heldout),
             "heldout_z": c.heldout.z, "heldout_bits_saved": c.heldout.bits_saved,
             "heldout_threshold": c.threshold, "rationale": sess.rationale[rid]}
        if c.confirmed:
            found.append({**e, "description": sess.descriptions.get(rid)})
        else:
            failed.append(e)
    n_focused = sum(1 for o in sess.origin.values() if o == "focused")
    return {"shape": sess.adapter.shape, "model": sess.cfg.model, "placebo": sess.cfg.placebo,
            "lock": vars(sess.lock), "n_tests": len(sess.results),
            "n_survey": len(sess.results) - n_focused, "n_focused": n_focused,
            "explore_threshold": threshold, "alpha": sess.cfg.alpha, "api_calls": api_calls,
            "confirmed": found, "failed_confirmation": failed,
            "hypotheses": sess.hypotheses, "summary": sess.hypotheses.get("report")}


def _p(x: float) -> str:
    """p-values below the float range print as a bound, never as zero."""
    return "< 1e-300" if x < 1e-300 else f"= {x:.2e}"


def render_markdown(rep: dict) -> str:
    L = [f"# Pattern report ({rep['shape']})", "",
         f"Tests run on the exploration part: {rep['n_tests']} ({rep['n_survey']} survey, "
         f"{rep['n_focused']} focused). Candidate threshold p < {rep['explore_threshold']:.2e} "
         f"(alpha {rep['alpha']} / tests). Model: {rep['model']}"
         + (" (PLACEBO: model saw random scores)" if rep["placebo"] else "") + ".", ""]
    if rep["summary"]:
        L += ["## Summary", "", rep["summary"], ""]
    L += [f"## Confirmed ({len(rep['confirmed'])})", ""]
    for f in rep["confirmed"]:
        L += [f"### {f['id']}: {f['test']}", "", f["description"] or "(no description)", "",
              f"- origin: {f['origin']}",
              f"- exploration: {f['explore_bits_saved']:.1f} bits saved, p {_p(f['explore_p'])}",
              f"- held-out: {f['heldout_bits_saved']:.1f} bits saved, z = {f['heldout_z']:.2f}, "
              f"p {_p(f['heldout_p'])} (threshold {f['heldout_threshold']:.2e})", ""]
    L += [f"## Failed confirmation ({len(rep['failed_confirmation'])})", ""]
    L += [f"- {f['id']}: {f['test']} (held-out p {_p(f['heldout_p'])})"
          for f in rep["failed_confirmation"]] or ["(none)"]
    return "\n".join(L) + "\n"
