"""Third pilot of the necessity study (bench/NECESSITY_PLAN.md, frozen at tag necessity-pilot-v3;
re-frozen at necessity-pilot-v3.1 after the screen crash noted in the plan).

Pilots 1 and 2 were null, with two design limits: the triple summary
ranked effects by a linear R^2 gain while the agent tests with distance correlation, and six
tables bound the rate only loosely. Pilot 3 fixes both.

View `dtriples` (agent/views.py): every y on every pair (a, b), ranked by the gain in distance
correlation of y on (a, b) jointly over the better single column, the dcor test's own
statistic, on a fixed 500-row subsample of the rows the agent sees; the 50 strongest.

Arms, both claude-sonnet-5-5 at medium effort, on the shuffled controls of the 22 confirmatory
tables and of 12 wider, messier tables (bench/wide_data.py), 9 runs each:
  logbased  no split; the view on all rows; findings judged on all rows by Bonferroni over every
            logged test (replay_bonf_confirm.job, unchanged)
  check     the usual split; the view on the exploration rows; the held-out check
34 tables x 2 arms x 9 runs = 612 runs. Every claim on a null control is false.

Stages (each resumable):  python bench/run_necessity_pilot3.py prep   [--workers 2]  (CPU only)
                          python bench/run_necessity_pilot3.py agents [--workers 2]
                          python bench/run_necessity_pilot3.py replay [--workers 2]
                          python bench/run_necessity_pilot3.py summary
Add --fake (and --only NAME,...) for a smoke test with the scripted client."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
WIDE = ("oml_372", "oml_378", "oml_4541", "oml_42121", "oml_42910", "oml_43078", "oml_43506",
        "oml_43510", "oml_43577", "oml_43615", "oml_43733", "oml_43764")
ARMS = ("logbased", "check")
REPS = 9
MAX_COST = 52.0
MODEL, EFFORT, KIND = "claude-sonnet-5-5", "medium", "dtriples"


def tables() -> tuple[str, ...]:
    import confirm_data as cd
    return tuple(cd.NAMES) + WIDE


class _Data:
    """confirm_data's interface for both table sets (null controls only)."""

    @staticmethod
    def load(name):
        if name.startswith("oml_"):
            import wide_data as wd
            return wd.load(name)
        import confirm_data as cd
        return cd.load(name)

    @staticmethod
    def null_copy(df, name):
        if name.startswith("oml_"):
            import wide_data as wd
            return wd.null_copy(df, name)
        import confirm_data as cd
        return cd.null_copy(df, name)


def paths(out: Path) -> dict:
    return {"screen_all": out / "screen_all", "screen_exp": out / "screen_exp",
            "views": out / "views_cache"}


def _shown_rows(name: str, arm: str):
    from patternagent.adapters.table import TableAdapter
    from patternagent.core.split import make_split
    data = _Data.null_copy(_Data.load(name), name)
    if arm == "logbased":
        return data, data
    explore, heldout, _ = make_split(TableAdapter(), data, 0.3, 0)
    return explore, heldout


def prep_job(name: str, arm: str, out: str) -> str:
    """Screen and view of the rows the agent will see, cached on disk (CPU only)."""
    from patternagent.adapters.table import TableAdapter
    from patternagent.agent import views, wide
    P = paths(Path(out))
    os.environ["PATTERNAGENT_VIEWS_CACHE"] = str(P["views"])
    t0 = time.perf_counter()
    shown, other = _shown_rows(name, arm)
    cache = (P["screen_all"] if arm == "logbased" else P["screen_exp"]) / f"{name}_null.json"
    wide.explore_all(TableAdapter(), shown, other, wide.WideConfig(), None, cache)
    t1 = time.perf_counter()
    views._dtriples_cached(shown)
    return f"{name} {arm}: screen {t1 - t0:.0f}s, view {time.perf_counter() - t1:.0f}s"


def agent_job(name: str, arm: str, rep: int, fake: bool, out: str) -> dict:
    from patternagent.adapters.table import TableAdapter
    from patternagent.agent import wide
    from run_agent_bench import cost, usage_of
    from run_wide import FakeClient
    P = paths(Path(out))
    os.environ["PATTERNAGENT_VIEWS_CACHE"] = str(P["views"])
    data = _Data.null_copy(_Data.load(name), name)
    run_dir = Path(out) / arm / "runs" / f"{name}_null_agent_{rep}"
    cache = (P["screen_all"] if arm == "logbased" else P["screen_exp"]) / f"{name}_null.json"
    t0, err, specs, extra, u = time.perf_counter(), None, [], {}, None
    try:
        cfg = wide.WideConfig(model=MODEL, effort=EFFORT, views=KIND, logbased=(arm == "logbased"),
                              seed=0)
        client = FakeClient(cfg.max_nominations) if fake else None
        if client is None:
            from patternagent.agent.client import make_client
            client = make_client()
        r = wide.run_wide_agent(TableAdapter(), data, client, cfg, run_dir, screen_cache=cache)
        specs = [c["spec"] for c in r["confirmed"]]
        extra = {"n_focused": r["n_focused"], "nominated": [x["test"] for x in r["nominated"]],
                 "summary": r.get("summary")}
        u = usage_of(run_dir)
    except Exception as e:  # recorded, never silently dropped
        err = f"{type(e).__name__}: {e}"
        try:  # the tokens were spent anyway: count them against the cap
            u = usage_of(run_dir)
        except Exception:
            u = None
    return {"name": name, "variant": "null", "arm": "agent", "pilot_arm": arm, "rep": rep,
            "error": err, "secs": round(time.perf_counter() - t0, 1),
            "n_confirmed": len(specs) if arm == "check" else 0,
            "n_reported": len(specs), "confirmed_specs": specs if arm == "check" else [],
            "usage": u, "cost_usd": round(cost(u, MODEL), 4) if u else 0.0, **extra}


def replay_job(row: dict, out: str) -> dict:
    import replay_bonf_confirm as rbc
    rbc.cd = _Data
    rbc.SRC, rbc.CACHE = Path(out) / "logbased", paths(Path(out))["screen_all"]
    try:
        return {**rbc.job(row), "pilot_arm": "logbased"}
    except Exception as e:  # recorded and counted in the summary, never silently dropped
        return {"name": row["name"], "rep": row["rep"], "pilot_arm": "logbased",
                "error": f"{type(e).__name__}: {e}", "n_claimed_bonf": 0, "m": 0}


def _load(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.open()] if p.exists() else []


def summary(out: Path) -> str:
    from scipy.stats import beta, binomtest
    rows = [r for r in _load(out / "results.jsonl") if not r["error"]]
    rep = {(r["name"], r["rep"]): r for r in _load(out / "replay.jsonl")}
    L = [f"necessity pilot 3: {len(rows)} runs, ${sum(r['cost_usd'] for r in rows):.2f}; "
         f"replayed {len(rep)}, replay errors {sum(1 for x in rep.values() if x.get('error'))}"]
    bad = {}
    for arm in ARMS:
        sel = [r for r in rows if r["pilot_arm"] == arm]
        if arm == "logbased":
            fc = [rep[(r["name"], r["rep"])] for r in sel if (r["name"], r["rep"]) in rep]
            hit = [x for x in fc if x["n_claimed_bonf"] > 0]
            n_runs, n_hit = len(fc), len(hit)
            bad[arm] = {x["name"] for x in hit}
            extra = f"median m {sorted(x['m'] for x in fc)[len(fc) // 2] if fc else '-'}"
        else:
            hit = [r for r in sel if r["n_confirmed"] > 0]
            n_runs, n_hit = len(sel), len(hit)
            bad[arm] = {r["name"] for r in hit}
            extra = ""
        ub = beta.ppf(0.95, n_hit + 1, n_runs - n_hit) if n_runs else float("nan")
        L.append(f"  {arm:9s} runs {n_runs}, runs with a false claim {n_hit} "
                 f"(one-sided 95% upper bound {ub:.3f}); tables {len(bad[arm])} {sorted(bad[arm])} {extra}")
    names = {r["name"] for r in rows}
    b, c = len(bad["logbased"] - bad["check"]), len(bad["check"] - bad["logbased"])
    L.append(f"N1 tables with a false claim, log-based only {b}, check only {c} of {len(names)}"
             + (f"; exact one-sided McNemar p {binomtest(b, b + c, 0.5, alternative='greater').pvalue:.3g}"
                if b + c else ""))
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("prep", "agents", "replay", "summary"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    out = HERE / "results" / ("necessity_pilot3_fake" if a.fake else "necessity_pilot3")
    out.mkdir(parents=True, exist_ok=True)
    names = tuple(a.only.split(",")) if a.only else tables()
    if a.stage == "summary":
        print(summary(out))
        return
    from run_agent_bench import _exit_with_parent
    if a.stage == "prep":
        todo = [(n, arm) for n in names for arm in ARMS]
        with ProcessPoolExecutor(a.workers, initializer=_exit_with_parent) as ex:
            for f in as_completed([ex.submit(prep_job, n, arm, str(out)) for n, arm in todo]):
                print(f"  {time.strftime('%H:%M')} {f.result()}", flush=True)
        return
    if a.stage == "agents":
        f = out / "results.jsonl"
        allrows = _load(f)
        rows = [r for r in allrows if not r["error"]]
        done = {(r["name"], r["pilot_arm"], r["rep"]) for r in rows}
        failed = [r for r in allrows if r["error"]]  # kept in a side file, cost still counted
        if failed:
            with (out / "results_failed.jsonl").open("a") as fh0:
                fh0.writelines(json.dumps(r) + "\n" for r in failed)
        todo = [(n, arm, r) for r in range(REPS) for n in names for arm in ARMS
                if (n, arm, r) not in done]
        for n, arm, r in todo:  # unfinished runs: set aside, not deleted
            d = out / arm / "runs" / f"{n}_null_agent_{r}"
            if d.exists():
                d.rename(d.with_name(d.name + f".stopped{int(time.time())}"))
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                cwd=HERE).stdout.strip()
        (out / "meta.json").write_text(json.dumps({"commit": commit, "tables": names, "arms": ARMS,
                                                   "reps": REPS, "fake": a.fake, "started":
                                                   time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
        spent = sum(r["cost_usd"] for r in rows + _load(out / "results_failed.jsonl"))
        print(f"pilot 3: {len(rows)} done, {len(todo)} to run, ${spent:.2f} so far", flush=True)
        with ProcessPoolExecutor(a.workers, initializer=_exit_with_parent) as ex, f.open("a") as fh:
            futs = [ex.submit(agent_job, *j, a.fake, str(out)) for j in todo]
            for i, fu in enumerate(as_completed(futs), 1):
                r = fu.result()
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                spent += r["cost_usd"]
                if r["error"]:
                    print(f"ERROR {r['name']} {r['pilot_arm']} {r['rep']}: {r['error']}", flush=True)
                print(f"  {i}/{len(todo)} {time.strftime('%H:%M')} ${spent:.2f}", flush=True)
                if spent > MAX_COST:
                    print(f"cost cap ${MAX_COST} passed; stopping", flush=True)
                    for fu2 in futs:
                        fu2.cancel()
                    break
        return
    rp = out / "replay.jsonl"
    have = {(r["name"], r["rep"]) for r in _load(rp)}
    rows = [r for r in _load(out / "results.jsonl")
            if not r["error"] and r["pilot_arm"] == "logbased" and (r["name"], r["rep"]) not in have]
    with ProcessPoolExecutor(a.workers) as ex, rp.open("a") as fh:
        for fu in as_completed([ex.submit(replay_job, r, str(out)) for r in rows]):
            fh.write(json.dumps(fu.result()) + "\n")
            fh.flush()
    if not a.fake:
        print(summary(out))


if __name__ == "__main__":
    main()
