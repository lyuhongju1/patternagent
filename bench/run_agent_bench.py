"""Run the agent arms on the planted benchmark. Usage:
    python bench/run_agent_bench.py TAG --shape table --arm agent|placebo|backbone
        [--plants a,b] [--reps 3] [--noise-reps 6] [--workers 4] [--model M] [--fake]

--fake replaces the model with a stand-in that ends every phase at once and runs no
focused tests. The agent arm must then reproduce the fixed survey exactly (plumbing check;
costs nothing). Writes bench/results/TAG/results.jsonl, one run folder per dataset, and
prints the tables plus token use and cost."""
from __future__ import annotations

import argparse
import json
import os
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
import run_bench  # noqa: E402

# $ per million tokens: input, output, cache read, cache write (5 min)
PRICES = {"claude-sonnet-5-5": (2.0, 10.0, 0.10, 2.5), "claude-opus-5-5": (4.0, 20.0, 0.20, 5.0),
          "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125)}


class FakeClient:
    """Ends every phase immediately; for describe_finding, describes nothing in numbers."""

    def __init__(self):
        self.messages = self

    def create(self, **kw):
        if "format" in kw.get("output_config", {}):
            return NS(content=[NS(type="text", text='{"claims": []}')], stop_reason="end_turn",
                      model="fake", usage=None)
        last = kw["messages"][-1]["content"]
        text = " ".join(b["text"] for b in last if isinstance(b, dict) and b.get("type") == "text")
        blocks = []
        if "Phase 5" in text:
            for line in text.splitlines():
                if line.startswith("{") and json.loads(line).get("confirmed"):
                    blocks.append(NS(type="tool_use", id=f"d{len(blocks)}", name="describe_finding",
                                     input={"result_id": json.loads(line)["id"],
                                            "description": "a confirmed structure"}))
        blocks.append(NS(type="tool_use", id="e", name="end_phase", input={"hypothesis": "none"}))
        return NS(content=blocks, stop_reason="tool_use", model="fake", usage=None)


def _exit_with_parent() -> None:
    """Pool initializer: a worker exits when the main process dies, so a stopped run leaves
    no orphans holding memory."""
    import multiprocessing as mp
    import threading

    parent = mp.parent_process()

    def watch():
        parent.join()
        os._exit(1)
    if parent is not None:
        threading.Thread(target=watch, daemon=True).start()


def model_claims(row: dict, run_dir: Path) -> list[dict]:
    """The backbone model's structured claims for a result row: `model_claims` if present,
    else old rows' `claims` if it still holds dicts, else re-read from the run's trace."""
    if "model_claims" in row:
        return row["model_claims"]
    old = row.get("claims", [])
    if all(isinstance(c, dict) for c in old) and old:
        return old
    for line in (run_dir / "trace.jsonl").open(encoding="utf-8"):
        e = json.loads(line)
        if e["kind"] == "api_call":
            return json.loads(next(t for t in e["content"] if t))["claims"]
    raise RuntimeError(f"no backbone claims for {run_dir}")


def usage_of(run_dir: Path) -> dict:
    tot = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
           "cache_creation_input_tokens": 0, "calls": 0, "models": []}
    tr = run_dir / "trace.jsonl"
    if not tr.exists():
        return tot
    for line in tr.open(encoding="utf-8"):
        e = json.loads(line)
        if e["kind"] != "api_call":
            continue
        tot["calls"] += 1
        if e.get("model_returned") and e["model_returned"] not in tot["models"]:
            tot["models"].append(e["model_returned"])
        for k in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                  "cache_creation_input_tokens"):
            tot[k] += int((e.get("usage") or {}).get(k) or 0)
    return tot


def cost(u: dict, model: str) -> float:
    pi, po, pr, pw = PRICES.get(model, (0, 0, 0, 0))
    return (u["input_tokens"] * pi + u["output_tokens"] * po + u["cache_read_input_tokens"] * pr
            + u["cache_creation_input_tokens"] * pw) / 1e6


def job(shape, arm, plant, strength, rep, outdir, model, fake) -> dict:
    from patternagent.agent.baseline import backbone_only
    from patternagent.agent.loop import AgentConfig, run_agent

    pl, cr = run_bench.SHAPES[shape]
    key = f"{plant}|{strength}|{rep}" if shape == "sequence" else f"table|{plant}|{strength}|{rep}"
    seed = zlib.crc32(key.encode())
    data, truth = {**pl.NOISE, **pl.PLANTS}[plant](strength, np.random.default_rng(seed))
    run_dir = Path(outdir) / "runs" / f"{plant}_{strength}_{rep}"
    if fake:
        client = FakeClient()
    else:
        from patternagent.agent.client import make_client
        client = make_client()
    t0 = time.perf_counter()
    err = None
    try:
        if arm == "backbone":
            run_dir.mkdir(parents=True)
            out = backbone_only(run_bench._adapter(shape), data, client, model=model,
                                trace_path=run_dir / "trace.jsonl")
            # stored under its own name: score_dataset() also writes a "claims" field
            confirmed, extra = out["confirmed"], {"model_claims": out["claims"]}
        else:
            rep_ = run_agent(run_bench._adapter(shape), data, client,
                             AgentConfig(model=model, placebo=(arm == "placebo")), run_dir)
            confirmed = rep_["confirmed"]
            extra = {"n_tests": rep_["n_tests"], "n_focused": rep_["n_focused"],
                     "confirmed_tests": [c["test"] for c in confirmed],
                     "confirmed_specs": [{"transform": c["transform"], "null": c["null"]}
                                         for c in confirmed]}
        score = cr.score_dataset(plant, truth, confirmed)
    except Exception as e:  # recorded, never silently dropped
        err, score, extra = f"{type(e).__name__}: {e}", {"detected": False, "any_false": False,
                                                          "false_claims": [], "claims": []}, {}
    u = usage_of(run_dir)
    return {"plant": plant, "strength": strength, "rep": rep, "data_seed": seed, "arm": arm,
            "truth": truth, "secs": round(time.perf_counter() - t0, 1), "error": err,
            "usage": u, "cost_usd": round(cost(u, model), 4), **score, **extra}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--shape", choices=sorted(run_bench.SHAPES), required=True)
    ap.add_argument("--arm", choices=["agent", "placebo", "backbone"], required=True)
    ap.add_argument("--plants", default="")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--noise-reps", type=int, default=6)
    ap.add_argument("--rep-start", type=int, default=0, help="first replicate (plants)")
    ap.add_argument("--noise-start", type=int, default=0, help="first replicate (noise)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="continue TAG: skip datasets already in results.jsonl")
    a = ap.parse_args()
    run_bench._use(a.shape)
    pl = run_bench.SHAPES[a.shape][0]
    want = set(a.plants.split(",")) if a.plants else None
    outdir = HERE / "results" / a.tag
    done = set()
    if a.resume:
        prev = outdir / "results.jsonl"
        done = {(r["plant"], r["strength"], r["rep"]) for r in map(json.loads, prev.open())
                if not r["error"]}
        print(f"resuming: {len(done)} datasets already done", flush=True)
    else:
        outdir.mkdir(parents=True, exist_ok=False)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            cwd=HERE).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                                text=True, cwd=HERE).stdout.strip())
    (outdir / ("meta_resume.json" if a.resume else "meta.json")).write_text(json.dumps(
        {"commit": commit, "dirty": dirty, **vars(a),
         "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    jobs = [(p, 0.0, r) for p in pl.NOISE if not want or p in want
            for r in range(a.noise_start, a.noise_reps)]
    jobs += [(p, s, r) for p in pl.PLANTS if not want or p in want
             for s in pl.STRENGTHS[p] for r in range(a.rep_start, a.reps)]
    jobs = [j for j in jobs if j not in done]
    rows = []
    if a.resume:  # keep the finished rows (errored ones are rerun), rescored with current criteria
        cr = run_bench.SHAPES[a.shape][1]
        rows = [r for r in map(json.loads, (outdir / "results.jsonl").open()) if not r["error"]]
        for r in rows:
            rd = outdir / "runs" / f"{r['plant']}_{r['strength']}_{r['rep']}"
            if a.arm == "backbone":
                from patternagent.agent.baseline import claim_to_test
                conf = [claim_to_test(a.shape, c) for c in model_claims(r, rd)]
            else:
                conf = json.loads((rd / "report.json").read_text())["confirmed"]
                r["confirmed_specs"] = [{"transform": c["transform"], "null": c["null"]} for c in conf]
            r.update(cr.score_dataset(r["plant"], r["truth"], conf))
        for p_, s_, r_ in jobs:  # unfinished runs from the stopped process: set aside, not deleted
            rd = outdir / "runs" / f"{p_}_{s_}_{r_}"
            if rd.exists():
                rd.rename(rd.with_name(rd.name + f".stopped{int(time.time())}"))
        (outdir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with ProcessPoolExecutor(a.workers, initializer=_exit_with_parent) as ex, (outdir / "results.jsonl").open("a") as f:
        futs = [ex.submit(job, a.shape, a.arm, *j, str(outdir), a.model, a.fake) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            if r["error"]:
                print(f"ERROR {r['plant']} {r['strength']} {r['rep']}: {r['error']}", flush=True)
            if i % 10 == 0:
                print(f"{i}/{len(jobs)} new done, ${sum(x['cost_usd'] for x in rows):.2f}", flush=True)
    txt = run_bench.tables(rows)
    n_err = sum(1 for r in rows if r["error"])
    tot = sum(r["cost_usd"] for r in rows)
    txt += f"\n\nerrors: {n_err}/{len(rows)}   cost: ${tot:.2f}   arm: {a.arm}   model: {a.model}"
    (outdir / "tables.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
