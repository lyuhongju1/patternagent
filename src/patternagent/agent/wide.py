"""The wide-table agent (bench/WIDE_PLAN.md).

Same division of labour as `loop.py` (the model chooses, code computes and decides), with
three changes that follow from WP2 and WP3:

1. Exploration is free. The guarantee comes from the held-out check (WP3), so the model sees
   everything code computes on the exploration part: the fixed survey and a full pairwise
   dependence screen (distance correlation, every column pair and every column against row
   position).
2. The model can run its own tests in the focused search: compression tests (`run_test`) and
   dependence tests (`run_dependence_test`; x may be up to three columns, so joint structure
   such as y depending on a and b together can be tested). Budget: `focused_budget` tests.
3. Candidates are nominated by the model: up to `max_nominations` test ids of any origin.
   Code re-tests each nominated test, frozen, on the untouched held-out part with a
   finite-sample valid permutation p-value, at alpha / (number nominated).

The fixed comparison rule (`top_k_rule`) nominates, from the same survey and screen, the
`max_nominations` tests with the smallest exploration p-values.
"""
from __future__ import annotations

import json
import math
from itertools import combinations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..core.confirm import confirm
from ..core.dependence import ROW as ROW_
from ..core.dependence import (DepResult, DepSpec, evaluate_dep, evaluate_dep_exact, exact_n,
                               pairs_screen)
from ..core.ledger import Ledger
from ..core.null import TestResult, evaluate, p_value
from ..core.spec import NullSpec, Step, TransformSpec, data_hash
from ..core.split import make_split
from .integrity import allowed_numbers, check_text
from .loop import TOOLS as BASE_TOOLS, Runner, ToolError, _catalog
from .trace import Trace

DEP_TOOL = {
    "name": "run_dependence_test",
    "description": (
        "Run one dependence test on the exploration part: a standard statistic between the "
        "columns x (one to three columns, or [\"__row__\"] for row position) and one column y, "
        "against shuffles of y's rows. statistic: dcor (distance correlation, any kind of "
        "dependence; with several x columns it tests whether y depends on them jointly, e.g. "
        "through an interaction), linear (largest canonical correlation), or rank (the same on "
        "ranks). Returns the statistic, its excess over the shuffles, z and p. Counts against "
        "the focused-search budget. Available only in the focused search phase."),
    "input_schema": {
        "type": "object",
        "properties": {
            "statistic": {"type": "string", "enum": ["dcor", "linear", "rank"]},
            "x": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3},
            "y": {"type": "string"},
            "rationale": {"type": "string", "description": "What this test checks, in one sentence."},
        },
        "required": ["statistic", "x", "y", "rationale"],
    },
}

NOMINATE_TOOL = {
    "name": "nominate",
    "description": (
        "Choose the tests to send to confirmation on the held-out part, by id (any test you "
        "have seen: survey S, screen D, focused F). Each is re-run unchanged on data nothing "
        "has looked at, at alpha divided by the number of tests nominated, so every extra "
        "nomination raises the bar for all of them. At most the stated maximum. Calling it "
        "again replaces the earlier list. Available only in the nomination phase."),
    "input_schema": {
        "type": "object",
        "properties": {"ids": {"type": "array", "items": {"type": "string"}},
                       "reason": {"type": "string"}},
        "required": ["ids", "reason"],
    },
}

TOOLS = [BASE_TOOLS[0], DEP_TOOL, NOMINATE_TOOL, BASE_TOOLS[1], BASE_TOOLS[2]]


@dataclass
class WideConfig:
    model: str = "claude-sonnet-5-5"
    effort: str = "medium"
    max_tokens: int = 16000
    alpha: float = 0.01
    n_shuffles: int = 64
    heldout_frac: float = 0.3
    seed: int = 0
    focused_budget: int = 30
    max_nominations: int = 10
    screen_shown: int = 30          # screen results shown to the model, most significant first
    max_turns_per_phase: int = 40
    max_nudges: int = 2
    placebo: bool = False           # kept for Runner compatibility; not used in wide-v1
    unchecked: bool = False         # control arm: no held-out check; reported tests are final
    views: str = ""                 # necessity study: "" | "pairs" | "triples", an unlogged
                                    # profile of the exploration rows (agent/views.py)
    logbased: bool = False          # necessity study: no split; the agent sees all rows and is
                                    # told its findings face Bonferroni over its logged tests


def _p(r) -> float:
    return p_value(r) if isinstance(r, TestResult) else r.p


def _positive(r) -> bool:
    return (r.bits_saved if isinstance(r, TestResult) else r.excess) > 0


def _cols(v) -> list:
    """Column list as the model may send it: a list, a JSON-encoded list, or one name."""
    if isinstance(v, str):
        t = v.strip()
        if t.startswith("["):
            try:
                v = json.loads(t)
            except ValueError:
                pass
        else:
            v = [t.strip('"')]
    if not isinstance(v, list):
        raise ValueError("x must be a list of column names")
    return [str(c).strip().strip('"') for c in v]


def _one(v) -> str:
    c = _cols(v)
    if len(c) != 1:
        raise ValueError("y must be one column name")
    return c[0]


@dataclass
class WideSession:
    adapter: Any
    explore: Any
    heldout: Any
    lock: Any
    cfg: WideConfig
    ledger: Ledger
    trace: Trace
    results: dict[str, Any] = field(default_factory=dict)      # id -> TestResult | DepResult
    origin: dict[str, str] = field(default_factory=dict)       # survey | screen | focused
    rationale: dict[str, str] = field(default_factory=dict)
    shown: set = field(default_factory=set)
    nominated: list[str] = field(default_factory=list)
    nomination_reason: str = ""
    hypotheses: dict[str, str] = field(default_factory=dict)
    descriptions: dict[str, str] = field(default_factory=dict)
    confirmed: dict[str, dict] = field(default_factory=dict)   # id -> held-out summary
    phase: str = "scoping"

    def add(self, r, origin: str, rationale: str = "") -> str:
        prefix = {"survey": "S", "screen": "D", "focused": "F"}[origin]
        rid = f"{prefix}{sum(1 for o in self.origin.values() if o == origin) + 1}"
        self.results[rid], self.origin[rid], self.rationale[rid] = r, origin, rationale
        return rid

    def view(self, rid: str) -> dict:
        r = self.results[rid]
        self.shown.add(rid)
        if isinstance(r, TestResult):
            return {"id": rid, "test": f"{r.transform_label} | {r.null_label}",
                    "bits_saved": round(r.bits_saved, 1), "z": round(r.z, 2),
                    "p": float(f"{p_value(r):.3g}")}
        return {"id": rid, "test": r.label, "statistic": round(r.stat, 4),
                "excess": round(r.excess, 4), "z": round(r.z, 2), "p": float(f"{r.p:.3g}")}

    def _budget(self) -> int:
        used = sum(1 for o in self.origin.values() if o == "focused")
        if self.phase != "focused":
            raise ToolError(f"tests can be run only in the focused search phase; the current "
                            f"phase is {self.phase}")
        if used >= self.cfg.focused_budget:
            raise ToolError(f"the focused-search budget of {self.cfg.focused_budget} tests is "
                            "used up; end the phase")
        return used

    def run_test(self, inp: dict) -> dict:
        used = self._budget()
        try:
            steps = tuple(Step(s["name"], dict(s.get("params") or {})) for s in inp["transform"])
            for s in steps:
                if any(str(k).startswith("_") for k in s.params):
                    raise ValueError("parameters starting with '_' are fitted state")
            r = evaluate(self.adapter, TransformSpec(steps),
                         NullSpec(inp["null"]["name"], dict(inp["null"].get("params") or {})),
                         self.explore, n=self.cfg.n_shuffles, seed=self.cfg.seed,
                         ledger=self.ledger, stage="focused")
        except (ValueError, KeyError, TypeError) as e:
            raise ToolError(f"{type(e).__name__}: {e}") from None
        rid = self.add(r, "focused", inp.get("rationale", ""))
        return {**self.view(rid), "focused_tests_left": self.cfg.focused_budget - used - 1}

    def run_dependence_test(self, inp: dict) -> dict:
        used = self._budget()
        try:
            spec = DepSpec.of(inp["statistic"], _cols(inp["x"]), _one(inp["y"]))
            r = evaluate_dep(spec, self.explore, n=self.cfg.n_shuffles, seed=self.cfg.seed,
                             stage="focused")
        except (ValueError, KeyError, TypeError) as e:
            raise ToolError(f"{type(e).__name__}: {e}") from None
        self.ledger.record(r.to_dict())
        rid = self.add(r, "focused", inp.get("rationale", ""))
        return {**self.view(rid), "focused_tests_left": self.cfg.focused_budget - used - 1}

    def nominate(self, inp: dict) -> dict:
        if self.phase != "nomination":
            raise ToolError("nominate is available only in the nomination phase")
        ids = list(dict.fromkeys(str(i) for i in inp["ids"]))
        bad = [i for i in ids if i not in self.shown]
        if bad:
            raise ToolError(f"unknown or unseen test ids: {bad}")
        if len(ids) > self.cfg.max_nominations:
            raise ToolError(f"at most {self.cfg.max_nominations} nominations; got {len(ids)}")
        self.nominated, self.nomination_reason = ids, inp.get("reason", "")
        if self.cfg.logbased:
            m = len(self.results)
            return {"ok": True, "nominated": ids, "logged_tests_m": m,
                    "threshold_on_all_rows": self.cfg.alpha / m}
        thr = self.cfg.alpha / len(ids) if ids else None
        return {"ok": True, "nominated": ids, "heldout_threshold": thr}

    def describe_finding(self, inp: dict) -> dict:
        if self.phase != "report":
            raise ToolError("describe_finding is available only in the report phase")
        rid = inp["result_id"]
        if rid not in self.confirmed:
            raise ToolError(f"{rid} is not a confirmed finding; confirmed: {sorted(self.confirmed)}")
        r = self.results[rid]
        allowed = (allowed_numbers(r.transform, r.null) if isinstance(r, TestResult)
                   else allowed_numbers(r.spec))
        bad = check_text(inp["description"], allowed)
        if bad:
            raise ToolError("description rejected: " + "; ".join(bad))
        self.descriptions[rid] = inp["description"]
        return {"ok": True, "still_to_describe": sorted(set(self.confirmed) - set(self.descriptions))}

    def end_phase(self, inp: dict) -> dict:
        text = inp["hypothesis"]
        if self.phase == "report":
            bad = check_text(text, set())
            if bad:
                raise ToolError("summary rejected: " + "; ".join(bad))
            missing = sorted(set(self.confirmed) - set(self.descriptions))
            if missing:
                raise ToolError(f"describe every confirmed finding first; missing: {missing}")
        self.hypotheses[self.phase] = text
        return {"ok": True, "phase_ended": self.phase}


# ---- confirmation (code only) --------------------------------------------------------------

def confirm_mixed(adapter, results: dict, ids: list[str], heldout, lock, *, alpha: float,
                  seed: int, ledger: Ledger | None = None) -> dict[str, dict]:
    """Held-out re-test of nominated tests at alpha / len(ids), finite-sample valid p for
    both kinds. Returns id -> summary (confirmed or not)."""
    out = {}
    if not ids:
        return out
    k = len(ids)
    thr = alpha / k
    comp = [i for i in ids if isinstance(results[i], TestResult)]
    if comp:
        # confirm() divides alpha by the length of the list it gets, so each compression
        # candidate is confirmed alone at alpha' = alpha / k (same threshold as the others).
        for i in comp:
            c = confirm(adapter, [results[i]], heldout, lock, alpha=thr, seed=seed, ledger=ledger,
                        exact=True, exact_min=exact_n(k, alpha, minimum=500))[0]
            h = c.heldout
            out[i] = {"confirmed": c.confirmed, "heldout_p": p_value(h), "heldout_z": h.z,
                      "heldout_effect": h.bits_saved, "threshold": thr, "n_null": h.n_null}
    for i in ids:
        r = results[i]
        if isinstance(r, TestResult):
            continue
        lock.verify_heldout(heldout)
        spec = DepSpec.of(r.spec["kind"], r.spec["x"], r.spec["y"])
        try:
            h = evaluate_dep_exact(spec, heldout, n=exact_n(k, alpha), threshold=thr, seed=seed)
        except ValueError as e:  # too few complete held-out rows: cannot be confirmed
            if "rows without missing values" not in str(e):
                raise
            out[i] = {"confirmed": False, "heldout_p": 1.0, "heldout_z": 0.0,
                      "heldout_effect": 0.0, "threshold": thr, "n_null": 0,
                      "untestable": str(e)}
            continue
        if ledger is not None:
            ledger.record(h.to_dict())
        out[i] = {"confirmed": bool(h.excess > 0 and h.p <= thr), "heldout_p": h.p,
                  "heldout_z": h.z, "heldout_effect": h.excess, "threshold": thr,
                  "n_null": h.n_null}
    return {i: out[i] for i in ids}


def top_k_rule(results: dict, k: int) -> list[str]:
    """Fixed nomination rule: the k tests (survey and screen) with the smallest exploration
    p-values among those with a positive effect; ties broken by larger z, then id."""
    pool = [(i, r) for i, r in results.items() if _positive(r)]
    pool.sort(key=lambda t: (_p(t[1]), -t[1].z, t[0]))
    return [i for i, _ in pool[:k]]


# ---- exploration that both the agent and the fixed rule see --------------------------------

def explore_all(adapter, explore, heldout, cfg: WideConfig, ledger: Ledger | None = None,
                screen_cache: Path | None = None) -> tuple[list, list]:
    """Survey (compression) and pairwise dcor screen on the exploration part. The screen is
    cached on disk by exploration data hash (it is deterministic and the slowest part)."""
    survey = [evaluate(adapter, t, nl, explore, n=cfg.n_shuffles, seed=cfg.seed, ledger=ledger,
                       stage="survey")
              for t, nl in adapter.survey(explore, n_min=len(heldout))]
    screen = None
    if screen_cache is not None and screen_cache.exists():
        d = json.loads(screen_cache.read_text())
        if d["data_hash"] == data_hash(explore):
            screen = [DepResult(**r) for r in d["results"]]
    if screen is None:
        screen = pairs_screen(explore, "dcor", n=cfg.n_shuffles, seed=cfg.seed,
                              stop_below=cfg.alpha)
        if screen_cache is not None:
            screen_cache.parent.mkdir(parents=True, exist_ok=True)
            screen_cache.write_text(json.dumps({"data_hash": data_hash(explore),
                                                "results": [r.to_dict() for r in screen]}))
    return survey, screen


# ---- prompts -------------------------------------------------------------------------------

def system_prompt(adapter, cfg: WideConfig) -> str:
    if cfg.logbased:
        return logbased_prompt(adapter, cfg)
    if cfg.unchecked:
        return unchecked_prompt(adapter, cfg)
    return f"""You are looking for real patterns in a wide table you have not seen before.

The run has six phases: scoping, survey, focused search, nomination, confirmation, report.
Code runs every test and computes every number. Two kinds of test exist. A compression test
applies a transform and asks whether the result compresses better than the same transform
applied to shuffled copies (which shuffle is used decides what is tested). A dependence test
computes a standard statistic between columns x and a column y against shuffles of y.

Everything in the survey, the screen and the focused search runs on an exploration part of
the rows. Looking costs nothing there: focused tests do not raise any threshold, and an unused
test is simply wasted. But exploration p-values are not evidence: with hundreds of tests,
some small p-values are chance. Evidence comes only from confirmation:
you nominate at most {cfg.max_nominations} tests, and code re-runs each one unchanged on a
held-out part that nothing has looked at, at {cfg.alpha} divided by the number nominated.
Nominating fewer tests lowers the bar for each; nominating chance results wastes it.

Your part: judge which results reflect real structure; use the whole focused search (up to
{cfg.focused_budget} tests) to look where the fixed survey and the pairwise screen cannot,
for example joint dependence of one column on two or three others, which pairwise tests miss
entirely, and to check or sharpen weak leads; then nominate the tests most likely to hold up, and explain confirmed findings in
plain words. When one test describes a structure more completely than several narrower ones
(for example a joint test of three columns against tests of its pairs), nominate the more
complete one. Never state a number you did not get from a tool. End every phase with
end_phase. Finding descriptions and the final summary go into the report, where code adds
every number: write them without numbers or statistics.

The data has shape "{adapter.shape}". Compression-test operations:

{_catalog(adapter)}
"""


def unchecked_prompt(adapter, cfg: WideConfig) -> str:
    """The same task and tools with no held-out check: the agent's reported tests are its
    final findings. Control arm for the agent-without-check comparison (step 2);
    the warning about chance results is kept, so the agent is told
    about multiple testing but has no held-out data to check against."""
    return f"""You are looking for real patterns in a wide table you have not seen before.

The run has five phases: scoping, survey, focused search, findings, report.
Code runs every test and computes every number. Two kinds of test exist. A compression test
applies a transform and asks whether the result compresses better than the same transform
applied to shuffled copies (which shuffle is used decides what is tested). A dependence test
computes a standard statistic between columns x and a column y against shuffles of y.

Looking costs nothing: focused tests do not raise any threshold, and an unused test is simply
wasted. With hundreds of tests, some small p-values are chance, so judge carefully. There is
no further check: at the end you report at most {cfg.max_nominations} tests as your findings,
and they are final, so report the tests that reflect real structure in the data.

Your part: judge which results reflect real structure; use the whole focused search (up to
{cfg.focused_budget} tests) to look where the fixed survey and the pairwise screen cannot,
for example joint dependence of one column on two or three others, which pairwise tests miss
entirely, and to check or sharpen weak leads; then report the tests that show real structure
and explain them in plain words. When one test describes a structure more completely than
several narrower ones (for example a joint test of three columns against tests of its pairs),
report the more complete one. Never state a number you did not get from a tool. End every
phase with end_phase. Finding descriptions and the final summary go into the report, where
code adds every number: write them without numbers or statistics.

The data has shape "{adapter.shape}". Compression-test operations:

{_catalog(adapter)}
"""


def logbased_prompt(adapter, cfg: WideConfig) -> str:
    """Necessity study: the usual log-based workflow. No rows are held out; the findings are
    judged on all rows by a Bonferroni correction over every test logged in the run. The
    profile shown in the survey phase is not a test and is not counted, as in a notebook."""
    return f"""You are looking for real patterns in a wide table you have not seen before.

The run has five phases: scoping, survey, focused search, findings, report.
Code runs every test and computes every number. Two kinds of test exist. A compression test
applies a transform and asks whether the result compresses better than the same transform
applied to shuffled copies (which shuffle is used decides what is tested). A dependence test
computes a standard statistic between columns x and a column y against shuffles of y.

You see all rows, and every test runs on all rows. Every test is logged: the fixed survey,
the pairwise screen and each focused test you run; call their number m. At the end you report
at most {cfg.max_nominations} tests as your findings. Code then judges each finding on all
rows with a Bonferroni correction over the log: a finding stands if its p-value, recomputed
with many more shuffles, is at most {cfg.alpha} divided by m. Each focused test adds one to m.
The exploratory profile shown in the survey phase is a summary, not a test, and is not
counted in m.

Your part: judge which results reflect real structure; use the focused search (up to
{cfg.focused_budget} tests) to look where the fixed survey and the pairwise screen cannot,
for example joint dependence of one column on two or three others, which pairwise tests miss
entirely; then report the tests that show real structure and explain them in plain words.
When one test describes a structure more completely than several narrower ones, report the
more complete one. Never state a number you did not get from a tool. End every phase with
end_phase. Finding descriptions and the final summary go into the report, where code adds
every number: write them without numbers or statistics.

The data has shape "{adapter.shape}". Compression-test operations:

{_catalog(adapter)}
"""


def _view_text(explore, kind: str, sess) -> str:
    """Unlogged view (necessity study). Built from the exploration rows only and never
    entered in the ledger; the trace records that it was shown."""
    from .views import profile
    text = profile(explore, kind, "all rows" if sess.cfg.logbased else "the exploration part")
    sess.trace.log("view_shown", view=kind, chars=len(text))
    return text


def run_wide_agent(adapter, data, client, cfg: WideConfig | None = None,
                   run_dir: str | Path | None = None, screen_cache: Path | None = None) -> dict:
    cfg = cfg or WideConfig()
    rd = Path(run_dir) if run_dir else None
    if rd:
        rd.mkdir(parents=True, exist_ok=False)
    explore, heldout, lock = make_split(adapter, data, cfg.heldout_frac, cfg.seed)
    if cfg.logbased:  # no rows held out: everything runs on all rows
        explore, heldout = data, data
    if rd:
        lock.save(rd / "split_lock.json")
    sess = WideSession(adapter, explore, heldout, lock, cfg,
                       Ledger(rd / "ledger.jsonl" if rd else None),
                       Trace(rd / "trace.jsonl" if rd else None))
    sess.trace.log("run_start", config=vars(cfg), data_hash=data_hash(data), lock=vars(lock),
                   shape=adapter.shape)
    runner = Runner(client, sess, system_prompt(adapter, cfg), tools=TOOLS)

    desc = adapter.describe(explore)
    nocheck = cfg.unchecked or cfg.logbased
    runner.phase("scoping", ("Phase 1, scoping. The data's description:\n" if nocheck else
                             "Phase 1, scoping. The data has been split; you see only the "
                             "exploration part. Its description:\n") + json.dumps(desc, default=str) +
                 "\n\nState what structure you expect and how you would look for it, then call "
                 "end_phase.")

    survey, screen = explore_all(adapter, explore, heldout, cfg, sess.ledger, screen_cache)
    for r in survey:
        sess.add(r, "survey")
    for r in screen:
        sess.add(r, "screen")
    s_rows = sorted((sess.view(i) for i, o in sess.origin.items() if o == "survey"),
                    key=lambda v: v["p"])
    d_ids = sorted((i for i, o in sess.origin.items() if o == "screen"),
                   key=lambda i: (sess.results[i].p, -sess.results[i].z))[:cfg.screen_shown]
    d_rows = [sess.view(i) for i in d_ids]
    runner.phase("survey", f"Phase 2, survey and screen, run by code"
                 f"{'' if nocheck else ' on the exploration part'}.\n"
                 f"Compression survey ({len(s_rows)} tests), most significant first:\n"
                 + "\n".join(json.dumps(v) for v in s_rows)
                 + f"\n\nPairwise distance-correlation screen: {len(screen)} tests (every column "
                 f"pair, and every column against row position as x = __row__); the "
                 f"{len(d_rows)} most significant:\n" + "\n".join(json.dumps(v) for v in d_rows)
                 + (("\n\n" + _view_text(explore, cfg.views, sess)) if cfg.views else "")
                 + "\n\nInterpret them: which results look like real structure, which may be "
                 "chance, and what neither battery can see. Call end_phase with the hypotheses "
                 "the focused search should test.")

    runner.phase("focused", f"Phase 3, focused search. You may run up to {cfg.focused_budget} "
                 "tests with run_test and run_dependence_test"
                 + ("; each one adds one to m. " if cfg.logbased else
                    "; they cost nothing, so use them all. " if cfg.unchecked else
                    ", on the exploration part; they cost nothing against confirmation, so use "
                    "them all. ")
                 + "Look where the survey and the screen cannot and sharpen leads. Call "
                 "end_phase when done.")
    if nocheck:
        runner.phase("nomination", f"Phase 4, findings. Call nominate with the ids of at most "
                     f"{cfg.max_nominations} tests that show real structure; these are your "
                     "final findings"
                     + (f", judged on all rows at {cfg.alpha} / m with m = {len(sess.results)} "
                        "logged tests" if cfg.logbased else "")
                     + ". Then call end_phase.")
        summ = {i: {"confirmed": True, "heldout_p": None, "heldout_z": None,
                    "heldout_effect": None, "threshold": None, "n_null": None}
                for i in sess.nominated}
        sess.phase = "report"
        sess.confirmed = dict(summ)
        sess.trace.log("findings_unchecked", nominated=sess.nominated)
        runner.phase("report", "Phase 5, report. "
                     + (f"Describe each of your {len(summ)} findings with describe_finding, "
                        if summ else "You reported no findings. ")
                     + "then call end_phase with a short summary of what the data shows and "
                     "what it does not.")
        report = build_report(sess, summ, runner.calls)
        if rd:
            (rd / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    runner.phase("nomination", f"Phase 4, nomination. Call nominate with the ids of at most "
                 f"{cfg.max_nominations} tests to confirm on the held-out part (threshold "
                 f"{cfg.alpha} divided by the number nominated), then call end_phase.")

    sess.phase = "confirmation"
    sess.confirmed = {}
    summ = confirm_mixed(adapter, sess.results, sess.nominated, heldout, lock, alpha=cfg.alpha,
                         seed=cfg.seed + 1, ledger=sess.ledger)
    sess.trace.log("confirmation", nominated=sess.nominated, results=summ)
    sess.confirmed = {i: s for i, s in summ.items() if s["confirmed"]}
    table = "\n".join(json.dumps({"id": i, "test": sess.view(i)["test"], "confirmed":
                                  s["confirmed"], "heldout_p": float(f"{s['heldout_p']:.3g}")})
                      for i, s in summ.items()) or "(nothing nominated)"
    runner.phase("report", "Phase 5, confirmation, was run by code. Held-out results:\n" + table
                 + "\n\nPhase 6, report. "
                 + (f"Describe each of the {len(sess.confirmed)} confirmed findings with "
                    "describe_finding, " if sess.confirmed else "Nothing was confirmed. ")
                 + "then call end_phase with a short summary of what the data shows and what "
                 "it does not.")

    report = build_report(sess, summ, runner.calls)
    if rd:
        (rd / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def spec_of(r) -> dict:
    """A test's specification in the form the criteria read."""
    if isinstance(r, TestResult):
        return {"type": "compression", "transform": r.transform, "null": r.null}
    return {"type": "dependence", **r.spec}


def build_report(sess: WideSession, summ: dict, api_calls: int) -> dict:
    nom = []
    for i, s in summ.items():
        r = sess.results[i]
        nom.append({"id": i, "origin": sess.origin[i], "test": sess.view(i)["test"],
                    "spec": spec_of(r), "explore_p": _p(r), **s,
                    "rationale": sess.rationale.get(i, ""),
                    "description": sess.descriptions.get(i)})
    n_f = sum(1 for o in sess.origin.values() if o == "focused")
    return {"shape": sess.adapter.shape, "model": sess.cfg.model, "lock": vars(sess.lock),
            "n_survey": sum(1 for o in sess.origin.values() if o == "survey"),
            "n_screen": sum(1 for o in sess.origin.values() if o == "screen"),
            "n_focused": n_f, "nominated": nom, "nomination_reason": sess.nomination_reason,
            "confirmed": [n for n in nom if n["confirmed"]], "api_calls": api_calls,
            "hypotheses": sess.hypotheses, "summary": sess.hypotheses.get("report")}


def run_fixed_rule(adapter, data, cfg: WideConfig | None = None, screen_cache: Path | None = None,
                   which: str = "both") -> dict:
    """The fixed comparison: same split, survey and screen; nominate the top k by exploration
    p (which = both | screen | survey); same confirmation."""
    cfg = cfg or WideConfig()
    explore, heldout, lock = make_split(adapter, data, cfg.heldout_frac, cfg.seed)
    survey, screen = explore_all(adapter, explore, heldout, cfg, None, screen_cache)
    results = {}
    if which in ("both", "survey"):
        results.update({f"S{j + 1}": r for j, r in enumerate(survey)})
    if which in ("both", "screen"):
        results.update({f"D{j + 1}": r for j, r in enumerate(screen)})
    ids = top_k_rule(results, cfg.max_nominations)
    summ = confirm_mixed(adapter, results, ids, heldout, lock, alpha=cfg.alpha, seed=cfg.seed + 1)
    nom = [{"id": i, "spec": spec_of(results[i]), "explore_p": _p(results[i]), **summ[i]}
           for i in ids]
    return {"nominated": nom, "confirmed": [n for n in nom if n["confirmed"]]}


def run_screen_bonferroni(adapter, data, cfg: WideConfig | None = None,
                          screen_cache: Path | None = None) -> dict:
    """Classic screen: every screen test with p < alpha / (number of screen tests) goes to
    confirmation (as in compare-v2), held-out at alpha / k with the valid rule."""
    cfg = cfg or WideConfig()
    explore, heldout, lock = make_split(adapter, data, cfg.heldout_frac, cfg.seed)
    _, screen = explore_all(adapter, explore, heldout, cfg, None, screen_cache)
    results = {f"D{j + 1}": r for j, r in enumerate(screen)}
    thr = cfg.alpha / len(screen)
    ids = [i for i, r in results.items() if r.excess > 0 and r.p < thr]
    summ = confirm_mixed(adapter, results, ids, heldout, lock, alpha=cfg.alpha, seed=cfg.seed + 1)
    nom = [{"id": i, "spec": spec_of(results[i]), "explore_p": _p(results[i]), **summ[i]}
           for i in ids]
    return {"nominated": nom, "confirmed": [n for n in nom if n["confirmed"]]}


def run_fixed_all(adapter, data, cfg: WideConfig | None = None,
                  screen_cache: Path | None = None) -> dict:
    """fixed (top k of survey + screen), fixed_screen (top k of screen) and screen_bonf
    (screen, Bonferroni at exploration), from one survey and screen; same confirmation.
    Identical decisions to running them separately (all randomness is keyed by spec and
    data)."""
    cfg = cfg or WideConfig()
    explore, heldout, lock = make_split(adapter, data, cfg.heldout_frac, cfg.seed)
    survey, screen = explore_all(adapter, explore, heldout, cfg, None, screen_cache)
    res_s = {f"S{j + 1}": r for j, r in enumerate(survey)}
    res_d = {f"D{j + 1}": r for j, r in enumerate(screen)}
    both = {**res_s, **res_d}
    thr = cfg.alpha / len(screen)
    joint = triangle_tests(res_d, explore, cfg)
    with_joint = {**both, **joint}
    picks = {"fixed": (both, top_k_rule(both, cfg.max_nominations)),
             "fixed_triangle": (with_joint, top_k_rule(with_joint, cfg.max_nominations)),
             "fixed_screen": (res_d, top_k_rule(res_d, cfg.max_nominations)),
             "screen_bonf": (res_d, [i for i, r in res_d.items() if r.excess > 0 and r.p < thr])}
    out = {}
    for name, (results, ids) in picks.items():
        summ = confirm_mixed(adapter, results, ids, heldout, lock, alpha=cfg.alpha,
                             seed=cfg.seed + 1)
        nom = [{"id": i, "spec": spec_of(results[i]), "explore_p": _p(results[i]), **summ[i]}
               for i in ids]
        out[name] = {"nominated": nom, "confirmed": [n for n in nom if n["confirmed"]]}
    return out


def triangle_tests(res_d: dict, explore, cfg: WideConfig) -> dict:
    """Scripted joint search: among the `screen_shown` most significant pairwise screen tests
    (the ones the agent is shown), every column triple whose three pairs are all present gets
    the joint tests dcor(a, b ; c) for each choice of c, run on the exploration part."""
    top = sorted((i for i, r in res_d.items() if r.spec["x"] != [ROW_]),
                 key=lambda i: (res_d[i].p, -res_d[i].z))[:cfg.screen_shown]
    edges = {frozenset([res_d[i].spec["x"][0], res_d[i].spec["y"]]) for i in top}
    cols = sorted({c for e in edges for c in e})
    out = {}
    for a, b, c in combinations(cols, 3):
        if {frozenset([a, b]), frozenset([a, c]), frozenset([b, c])} <= edges:
            for x, y in (([a, b], c), ([a, c], b), ([b, c], a)):
                r = evaluate_dep(DepSpec.of("dcor", x, y), explore, n=cfg.n_shuffles,
                                 seed=cfg.seed, stage="triangle")
                out[f"T{len(out) + 1}"] = r
    return out

