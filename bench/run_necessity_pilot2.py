"""Second pilot of the necessity study (bench/NECESSITY_PLAN.md, revision frozen at tag
necessity-pilot-v2). The first pilot (bench/run_necessity_pilot.py) gave no false claim under
either rule, so, by the plan's rule, the view design was revised.

Arm `logbased`: the confirm-v1 agent (claude-sonnet-5-5, medium effort) with no split. It sees
all rows, the same unlogged view computed on all rows, and is told its findings face a
Bonferroni correction over every logged test (wide.WideConfig(logbased=True)). Each run is
judged by that rule: the full-data replay at alpha / m (bench/replay_bonf_confirm.job,
unchanged; m = logged survey and focused tests plus the screen). Same six shuffled controls,
both view kinds, 2 runs each: 24 runs. The comparison arm, the check, is the first pilot's 24
runs (same tables, views, model and effort). Every claim on a null control is false.

Usage:  python bench/run_necessity_pilot2.py [--workers 2]
        python bench/run_necessity_pilot2.py --summary"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "results" / "necessity_pilot2"
CACHE = OUT / "screen_cache"          # screens on all rows, kept apart from the confirm cache
PILOT1 = HERE / "results" / "necessity_pilot"
TABLES = ("student", "wdbc", "mushroom", "german", "hitters", "bank")
KINDS = ("pairs", "triples")
REPS = 2
MAX_COST = 15.0
MODEL, EFFORT = "claude-sonnet-5-5", "medium"


def agent_job(name: str, kind: str, rep: int, fake: bool, out: str) -> dict:
    OUT = Path(out)
    CACHE = OUT / "screen_cache"
    import confirm_data as cd
    from patternagent.adapters.table import TableAdapter
    from patternagent.agent import wide
    from run_agent_bench import cost, usage_of
    from run_wide import FakeClient

    data = cd.null_copy(cd.load(name), name)
    run_dir = OUT / kind / "runs" / f"{name}_null_agent_{rep}"
    t0, err, specs, extra, u = time.perf_counter(), None, [], {}, None
    try:
        cfg = wide.WideConfig(model=MODEL, effort=EFFORT, views=kind, logbased=True)
        if fake:
            client = FakeClient(cfg.max_nominations)
        else:
            from patternagent.agent.client import make_client
            client = make_client()
        r = wide.run_wide_agent(TableAdapter(), data, client, cfg, run_dir,
                                screen_cache=CACHE / f"{name}_null.json")
        specs = [c["spec"] for c in r["confirmed"]]
        extra = {"n_focused": r["n_focused"], "nominated": [x["test"] for x in r["nominated"]],
                 "summary": r.get("summary")}
        u = usage_of(run_dir)
    except Exception as e:  # recorded, never silently dropped
        err = f"{type(e).__name__}: {e}"
    return {"name": name, "variant": "null", "arm": "agent", "rep": rep, "views": kind,
            "error": err, "secs": round(time.perf_counter() - t0, 1),
            "n_reported": len(specs), "confirmed_specs": [], "usage": u,
            "cost_usd": round(cost(u, MODEL), 4) if u else 0.0, **extra}


def replay_job(row: dict, out: str) -> dict:
    import replay_bonf_confirm as rbc
    rbc.SRC, rbc.CACHE = Path(out) / row["views"], Path(out) / "screen_cache"
    return {**rbc.job(row), "views": row["views"]}


def _load(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.open()] if p.exists() else []


def summary() -> str:
    from scipy.stats import binomtest
    rows = _load(OUT / "results.jsonl")
    rep = {(r["name"], r["views"], r["rep"]): r for r in _load(OUT / "replay.jsonl")}
    p1 = [r for r in _load(PILOT1 / "results.jsonl") if not r["error"]]
    L = [f"necessity pilot 2 (logbased): {len(rows)} runs, "
         f"{sum(1 for r in rows if r['error'])} errors, ${sum(r['cost_usd'] for r in rows):.2f}; "
         f"replayed {len(rep)}"]
    lb_tab, ck_tab = set(), {r["name"] for r in p1 if r["n_confirmed"] > 0}
    for kind in KINDS:
        sel = [r for r in rows if r["views"] == kind and not r["error"]]
        rp = [rep[k] for k in ((r["name"], kind, r["rep"]) for r in sel) if k in rep]
        lg = [x for x in rp if x["n_claimed_bonf"] > 0]
        lb_tab |= {x["name"] for x in lg}
        tests = [t for x in rp for t in x["tests"] if "p" in t]
        L.append(f"  {kind:8s} log-based: runs {len(rp)}, runs with a false claim {len(lg)} "
                 f"({sum(x['n_claimed_bonf'] for x in rp)} claims), tables {sorted({x['name'] for x in lg})}; "
                 f"reported tests {len(tests)}, median m {sorted(x['m'] for x in rp)[len(rp) // 2] if rp else '-'}, "
                 f"median focused {sorted(r['n_focused'] for r in sel)[len(sel) // 2] if sel else '-'}")
        k1 = [r for r in p1 if r["views"] == kind]
        L.append(f"  {kind:8s} check (pilot 1): runs {len(k1)}, runs with a false claim "
                 f"{sum(r['n_confirmed'] > 0 for r in k1)}")
    b, c = len(lb_tab - ck_tab), len(ck_tab - lb_tab)
    L.append(f"tables with a false claim: log-based {len(lb_tab)}/6, check {len(ck_tab)}/6; "
             f"discordant {b} vs {c}" + (f", one-sided sign p {binomtest(b, b + c, 0.5, alternative='greater').pvalue:.3g}"
                                        if b + c else ""))
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    global OUT, CACHE
    if a.fake:
        OUT = HERE / "results" / "necessity_pilot2_fake"
        CACHE = OUT / "screen_cache"
    if a.summary:
        print(summary())
        return
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "results.jsonl"
    rows = [r for r in _load(f) if not r["error"]]
    done = {(r["name"], r["views"], r["rep"]) for r in rows}
    tables = tuple(a.only.split(",")) if a.only else TABLES
    todo = [(n, k, r) for n in tables for k in KINDS for r in range(REPS) if (n, k, r) not in done]
    for n, k, r in todo:  # unfinished runs: set aside, not deleted
        d = OUT / k / "runs" / f"{n}_null_agent_{r}"
        if d.exists():
            d.rename(d.with_name(d.name + f".stopped{int(time.time())}"))
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    (OUT / "meta.json").write_text(json.dumps({"commit": commit, "tables": tables, "kinds": KINDS,
                                               "reps": REPS, "fake": a.fake,
                                               "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    print(f"pilot 2: {len(rows)} done, {len(todo)} to run", flush=True)
    # screens on all rows first, one per table, so two workers never race on a cache file
    for n in tables:
        if not (CACHE / f"{n}_null.json").exists():
            import confirm_data as cd
            from patternagent.adapters.table import TableAdapter
            from patternagent.agent import wide
            cfg = wide.WideConfig()
            data = cd.null_copy(cd.load(n), n)
            wide.explore_all(TableAdapter(), data, data, cfg, None, CACHE / f"{n}_null.json")
            print(f"  screen {n} done {time.strftime('%H:%M')}", flush=True)
    spent = sum(r["cost_usd"] for r in rows)
    from run_agent_bench import _exit_with_parent
    with ProcessPoolExecutor(a.workers, initializer=_exit_with_parent) as ex, f.open("a") as out:
        futs = [ex.submit(agent_job, *j, a.fake, str(OUT)) for j in todo]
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
    have = {(r["name"], r["views"], r["rep"]) for r in _load(rp_f)}
    with ProcessPoolExecutor(a.workers) as ex, rp_f.open("a") as out:
        futs = [ex.submit(replay_job, r, str(OUT)) for r in rows
                if not r["error"] and (r["name"], r["views"], r["rep"]) not in have]
        for fu in as_completed(futs):
            out.write(json.dumps(fu.result()) + "\n")
            out.flush()
    if not a.fake:
        print(summary())


if __name__ == "__main__":
    main()
