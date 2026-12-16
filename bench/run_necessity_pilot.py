"""Pilot of the necessity study (bench/NECESSITY_PLAN.md, frozen at tag necessity-pilot-v1).

The confirm-v1 agent (claude-sonnet-5-5, medium effort) on the shuffled null controls of the six
widest confirmatory tables, shown an unlogged view of the exploration rows ("pairs" or
"triples", agent/views.py), 2 runs each: 24 runs. Each run is then judged two ways, by the
held-out check (as run) and by the full-data Bonferroni replay over every logged test
(bench/replay_bonf_confirm.job, unchanged). Every claim on a null control is false.

Usage:  python bench/run_necessity_pilot.py [--workers 2]
        python bench/run_necessity_pilot.py --summary"""
from __future__ import annotations

import argparse
import functools
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "results" / "necessity_pilot"
TABLES = ("student", "wdbc", "mushroom", "german", "hitters", "bank")  # six widest of the 22
KINDS = ("pairs", "triples")
REPS = 2
MAX_COST = 15.0


def agent_job(name: str, kind: str, rep: int) -> dict:
    import run_confirm
    from patternagent.agent import wide
    from run_agent_bench import _exit_with_parent  # noqa: F401
    base = wide.WideConfig
    wide.WideConfig = functools.partial(base, views=kind)
    try:
        r = run_confirm.job(name, "null", "agent", rep, str(OUT / kind), "claude-sonnet-5-5",
                            "medium", False)
    finally:
        wide.WideConfig = base
    return {**r, "views": kind}


def replay_job(row: dict) -> dict:
    import replay_bonf_confirm as rbc
    rbc.SRC = OUT / row["views"]
    return {**rbc.job(row), "views": row["views"]}


def summary() -> str:
    from scipy.stats import beta
    rows = [json.loads(x) for x in (OUT / "results.jsonl").open()]
    rep = {(r["name"], r["views"], r["rep"]): r for r in map(json.loads, (OUT / "replay.jsonl").open())} \
        if (OUT / "replay.jsonl").exists() else {}
    L = [f"necessity pilot: {len(rows)} agent runs, {sum(1 for r in rows if r['error'])} errors, "
         f"${sum(r['cost_usd'] for r in rows):.2f}; replayed {len(rep)}"]
    for kind in KINDS:
        sel = [r for r in rows if r["views"] == kind and not r["error"]]
        if not sel:
            continue
        ck = [r for r in sel if r["n_confirmed"] > 0]
        rp = [rep[(r["name"], kind, r["rep"])] for r in sel if (r["name"], kind, r["rep"]) in rep]
        lg = [x for x in rp if x["n_claimed_bonf"] > 0]
        L.append(f"  {kind:8s} runs {len(sel)}: false claim under the check {len(ck)} "
                 f"({sum(r['n_confirmed'] for r in sel)} claims); under the log-based correction "
                 f"{len(lg)} of {len(rp)} ({sum(x['n_claimed_bonf'] for x in rp)} claims); "
                 f"median m {sorted(x['m'] for x in rp)[len(rp) // 2] if rp else '-'}")
        L.append(f"           tables with a log-based false claim {sorted({x['name'] for x in lg})}; "
                 f"smallest replay p over m: "
                 f"{min((t['p'] * x['m'] for x in rp for t in x['tests'] if 'p' in t), default=None)}")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        print(summary())
        return
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "results.jsonl"
    rows = [r for r in (json.loads(x) for x in f.open()) if not r["error"]] if f.exists() else []
    done = {(r["name"], r["views"], r["rep"]) for r in rows}
    todo = [(n, k, r) for n in TABLES for k in KINDS for r in range(REPS) if (n, k, r) not in done]
    for n, k, r in todo:  # unfinished runs: set aside, not deleted
        d = OUT / k / "runs" / f"{n}_null_agent_{r}"
        if d.exists():
            d.rename(d.with_name(d.name + f".stopped{int(time.time())}"))
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    (OUT / "meta.json").write_text(json.dumps({"commit": commit, "tables": TABLES, "kinds": KINDS,
                                               "reps": REPS, "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    print(f"pilot: {len(rows)} done, {len(todo)} to run", flush=True)
    spent = sum(r["cost_usd"] for r in rows)
    from run_agent_bench import _exit_with_parent
    with ProcessPoolExecutor(a.workers, initializer=_exit_with_parent) as ex, f.open("a") as out:
        futs = [ex.submit(agent_job, *j) for j in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            rows.append(r)
            out.write(json.dumps(r) + "\n")
            out.flush()
            spent += r["cost_usd"]
            if r["error"]:
                print(f"ERROR {r['name']} {r['views']} {r['rep']}: {r['error']}", flush=True)
            print(f"  {i}/{len(todo)} {time.strftime('%H:%M')} ${spent:.2f}", flush=True)
            if spent > MAX_COST:
                print(f"cost cap ${MAX_COST} passed; stopping", flush=True)
                for fu2 in futs:
                    fu2.cancel()
                break
    rp_f = OUT / "replay.jsonl"
    have = {(r["name"], r["views"], r["rep"]) for r in map(json.loads, rp_f.open())} if rp_f.exists() else set()
    with ProcessPoolExecutor(a.workers) as ex, rp_f.open("a") as out:
        futs = [ex.submit(replay_job, r) for r in rows
                if not r["error"] and (r["name"], r["views"], r["rep"]) not in have]
        for fu in as_completed(futs):
            out.write(json.dumps(fu.result()) + "\n")
            out.flush()
    print(summary())


if __name__ == "__main__":
    main()
