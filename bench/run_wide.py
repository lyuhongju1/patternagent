"""Run one arm of the wide-table evaluation (bench/WIDE_PLAN.md). Usage:
    python bench/run_wide.py TAG --arm ARM [--plants a,b] [--reps R] [--rep-start S]
        [--noise-reps R] [--noise-start S] [--workers N] [--model M] [--fake] [--resume]

Arms: agent (model-guided, API), fixed (top-k of survey + screen by exploration p; also
computes fixed_screen and screen_bonf in the same pass, stored under "alt"),
fixed_screen (top-k of the screen only), screen_bonf (screen, Bonferroni at exploration),
survey (fixed compression survey, exact confirmation).
--fake (agent arm only): a stand-in model that nominates the k smallest p-values among the
tests it was shown and runs no focused test; it should match the fixed arm (plumbing check).
The dcor screen is cached per dataset in bench/results/wide_screen_cache (shared by arms)."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wide_criteria as wc  # noqa: E402
import wide_plants as wp  # noqa: E402
from run_agent_bench import _exit_with_parent, cost, usage_of  # noqa: E402

CACHE = HERE / "results" / "wide_screen_cache"
ARMS = ["agent", "agent_unchecked", "fixed", "fixed_screen", "screen_bonf", "survey"]


def dataset(plant, strength, rep):
    seed = zlib.crc32(f"wide|{plant}|{strength}|{rep}".encode())
    data, truth = {**wp.NOISE, **wp.PLANTS}[plant](strength, np.random.default_rng(seed))
    return data, truth, seed


class FakeClient:
    """Nominates the k smallest p-values (positive effect) among shown tests; no focused tests."""

    def __init__(self, k=10):
        self.messages, self.k, self.rows = self, k, []

    def create(self, **kw):
        last = kw["messages"][-1]["content"]
        text = " ".join(b["text"] for b in last if isinstance(b, dict) and b.get("type") == "text")
        for line in text.splitlines():
            if line.startswith("{") and '"p"' in line:
                self.rows.append(json.loads(line))
        blocks = []
        if "Phase 4, nomination" in text or "Phase 4, findings" in text:
            pos = [r for r in self.rows if r.get("bits_saved", r.get("excess", 0)) > 0]
            pos.sort(key=lambda r: (r["p"], -r["z"]))
            ids = [r["id"] for r in pos[:self.k]]
            self.ids = ids
            blocks.append(NS(type="tool_use", id="n", name="nominate", input={"ids": ids, "reason": "fake"}))
        if "Phase 5, report" in text:
            for i in getattr(self, "ids", []):
                blocks.append(NS(type="tool_use", id=f"d{len(blocks)}", name="describe_finding",
                                 input={"result_id": i, "description": "a reported structure"}))
        if "Phase 6, report" in text:
            for line in text.splitlines():
                if line.startswith("{") and json.loads(line).get("confirmed"):
                    blocks.append(NS(type="tool_use", id=f"d{len(blocks)}", name="describe_finding",
                                     input={"result_id": json.loads(line)["id"],
                                            "description": "a confirmed structure"}))
        blocks.append(NS(type="tool_use", id="e", name="end_phase", input={"hypothesis": "none"}))
        return NS(content=blocks, stop_reason="tool_use", model="fake", usage=None)


def job(arm, plant, strength, rep, outdir, model, fake, effort) -> dict:
    from patternagent.adapters.table import TableAdapter
    from patternagent.agent import wide
    from patternagent.survey import run_survey

    data, truth, seed = dataset(plant, strength, rep)
    ad = TableAdapter()
    cache = CACHE / f"{plant}_{strength}_{rep}.json"
    run_dir = Path(outdir) / "runs" / f"{plant}_{strength}_{rep}"
    cfg = wide.WideConfig(model=model, effort=effort, unchecked=(arm == "agent_unchecked"))
    t0, err, extra, specs = time.perf_counter(), None, {}, []
    try:
        if arm in ("agent", "agent_unchecked"):
            if fake:
                client = FakeClient(cfg.max_nominations)
            else:
                from patternagent.agent.client import make_client
                client = make_client()
            rep_ = wide.run_wide_agent(ad, data, client, cfg, run_dir, screen_cache=cache)
            specs = [c["spec"] for c in rep_["confirmed"]]
            extra = {"n_focused": rep_["n_focused"], "nominated": [n["test"] for n in rep_["nominated"]],
                     "nominated_origin": [n["origin"] for n in rep_["nominated"]],
                     "confirmed_tests": [c["test"] for c in rep_["confirmed"]],
                     "explore_p": [n["explore_p"] for n in rep_["nominated"]]}
        elif arm == "fixed":  # also fixed_screen and screen_bonf, under "alt"
            outs = wide.run_fixed_all(ad, data, cfg, cache)
            specs = [c["spec"] for c in outs["fixed"]["confirmed"]]
            extra = {"nominated": [n["spec"] for n in outs["fixed"]["nominated"]],
                     "alt": {k: {**wc.score_dataset(plant, truth, [c["spec"] for c in v["confirmed"]]),
                                 "n_nominated": len(v["nominated"]),
                                 "confirmed_specs": [c["spec"] for c in v["confirmed"]]}
                             for k, v in outs.items() if k != "fixed"}}
        elif arm == "fixed_screen":
            out = wide.run_fixed_rule(ad, data, cfg, cache, "screen")
            specs = [c["spec"] for c in out["confirmed"]]
            extra = {"nominated": [n["spec"] for n in out["nominated"]]}
        elif arm == "screen_bonf":
            out = wide.run_screen_bonferroni(ad, data, cfg, cache)
            specs = [c["spec"] for c in out["confirmed"]]
            extra = {"n_candidates": len(out["nominated"])}
        elif arm == "survey":
            s = run_survey(ad, data, early_stop=True, exact_confirm=True).summary()
            specs = [{"type": "compression", "transform": c["transform"], "null": c["null"]}
                     for c in s["confirmed"]]
        else:
            raise ValueError(arm)
        score = wc.score_dataset(plant, truth, specs)
    except Exception as e:  # recorded, never silently dropped
        err = f"{type(e).__name__}: {e}"
        score = {"detected": False, "detected_loose": False, "any_false": False,
                 "false_claims": [], "claims": []}
    u = usage_of(run_dir) if arm in ("agent", "agent_unchecked") else None
    return {"plant": plant, "strength": strength, "rep": rep, "data_seed": seed, "arm": arm,
            "truth": truth, "secs": round(time.perf_counter() - t0, 1), "error": err,
            "confirmed_specs": specs, "usage": u,
            "cost_usd": round(cost(u, model), 4) if u else 0.0, **score, **extra}


def eval_jobs(plants=None, reps=(0, 5), noise_reps=(0, 20)):
    jobs = [(p, 0.0, r) for p in wp.NOISE for r in range(*noise_reps)]
    jobs += [(p, s, r) for p in wp.PLANTS for s in wp.STRENGTHS[p] for r in range(*reps)]
    return [j for j in jobs if not plants or j[0] in plants]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--plants", default="")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--rep-start", type=int, default=0)
    ap.add_argument("--noise-reps", type=int, default=20)
    ap.add_argument("--noise-start", type=int, default=0)
    ap.add_argument("--strengths", default="", help="comma list of strength indices (0-4)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    outdir = HERE / "results" / a.tag
    plants = set(a.plants.split(",")) if a.plants else None
    jobs = eval_jobs(plants, (a.rep_start, a.reps), (a.noise_start, a.noise_reps))
    if a.strengths:
        keep = {int(i) for i in a.strengths.split(",")}
        jobs = [j for j in jobs if j[1] == 0.0 or wp.STRENGTHS[j[0]].index(j[1]) in keep]
    rows = []
    if a.resume:
        rows = [r for r in map(json.loads, (outdir / "results.jsonl").open()) if not r["error"]]
        done = {(r["plant"], r["strength"], r["rep"]) for r in rows}
        for p_, s_, r_ in jobs:  # unfinished agent runs: set aside, not deleted
            rd = outdir / "runs" / f"{p_}_{s_}_{r_}"
            if (p_, s_, r_) not in done and rd.exists():
                rd.rename(rd.with_name(rd.name + f".stopped{int(time.time())}"))
        jobs = [j for j in jobs if j not in done]
        (outdir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"resuming: {len(rows)} done, {len(jobs)} to run", flush=True)
    else:
        outdir.mkdir(parents=True, exist_ok=False)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src", "bench/*.py"],
                                capture_output=True, text=True, cwd=HERE.parent).stdout.strip())
    (outdir / ("meta_resume.json" if a.resume else "meta.json")).write_text(json.dumps(
        {"commit": commit, "dirty": dirty, **vars(a), "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    print(f"{a.tag} {a.arm}: {len(jobs)} datasets", flush=True)
    with ProcessPoolExecutor(a.workers, initializer=_exit_with_parent) as ex, \
            (outdir / "results.jsonl").open("a") as f:
        futs = [ex.submit(job, a.arm, *j, str(outdir), a.model, a.fake, a.effort) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            if r["error"]:
                print(f"ERROR {r['plant']} {r['strength']} {r['rep']}: {r['error']}", flush=True)
            if i % 10 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  ${sum(x['cost_usd'] for x in rows):.2f}", flush=True)
    print(summary(rows))


def summary(rows) -> str:
    from collections import defaultdict
    L = []
    by = defaultdict(list)
    for r in rows:
        by[r["plant"]].append(r)
    for p, rs in sorted(by.items()):
        if p in wp.NOISE:
            L.append(f"{p:12s} false-claim datasets {sum(r['any_false'] for r in rs)}/{len(rs)}")
            continue
        cells = defaultdict(list)
        for r in rs:
            cells[r["strength"]].append(r)
        L.append(f"{p:12s} " + "  ".join(
            f"{s}: {sum(r['detected'] for r in c)}/{sum(r['detected_loose'] for r in c)}/{len(c)}"
            for s, c in sorted(cells.items())) + f"   false {sum(r['any_false'] for r in rs)}")
    plant_rows = [r for r in rows if r["plant"] in wp.PLANTS]
    L.append(f"detected {sum(r['detected'] for r in plant_rows)}/{len(plant_rows)}  loose "
             f"{sum(r['detected_loose'] for r in plant_rows)}  false-claim datasets "
             f"{sum(r['any_false'] for r in rows)}/{len(rows)}  errors "
             f"{sum(1 for r in rows if r['error'])}  cost ${sum(r['cost_usd'] for r in rows):.2f}")
    return "\n".join(L)


if __name__ == "__main__":
    main()
