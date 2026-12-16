"""Confirmatory study (plan: bench/CONFIRM_PLAN.md, frozen at tag confirm-v1). Usage:
    python bench/run_confirm.py TAG [--workers N] [--repeats R] [--fake] [--only NAME,...]
    python bench/run_confirm.py TAG --summary
Jobs: for each of the 23 tables (bench/confirm_data.py) and its null control,
  agent            the wide-v1 agent with held-out confirmation, R repeats
  agent_hidden     the same agent on the table with names and text labels hidden, R repeats
  standard_bonf    every pair on the full table, Bonferroni (bench/standard_script.py), once
and on the null controls only,
  agent_unchecked  the same agent with no held-out check, 1 run.
On real tables the outcome is which cited known relationships were rediscovered; on null
controls every claim is false."""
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
import confirm_data as cd  # noqa: E402
from real_data import sides  # noqa: E402
from run_agent_bench import _exit_with_parent, cost, usage_of  # noqa: E402
from run_wide import FakeClient  # noqa: E402
from standard_script import standard_bonf  # noqa: E402

CACHE = HERE / "results" / "confirm_screen_cache"
MAX_COST = 30.0
AGENT_ARMS = ("agent", "agent_hidden", "agent_unchecked")


def jobs(repeats: int, only=None) -> list[tuple]:
    out = []
    for n in cd.NAMES:
        if only and n not in only:
            continue
        for v in ("real", "null"):
            out.append((n, v, "standard_bonf", 0))
            out += [(n, v, "agent", r) for r in range(repeats)]
            out += [(n, v, "agent_hidden", r) for r in range(repeats)]
            if v == "null":
                out.append((n, v, "agent_unchecked", 0))
    return out


def hits(specs: list[dict], pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Pairs (a, b) with a claimed test that puts a on one side and b on the other."""
    out = []
    for a, b in pairs:
        for spec in specs:
            s = sides(spec)
            if s and ((a in s[0] and b in s[1]) or (b in s[0] and a in s[1])):
                out.append((a, b))
                break
    return out


def job(name, variant, arm, rep, outdir, model, effort, fake) -> dict:
    from patternagent.adapters.table import TableAdapter
    from patternagent.agent import wide

    df = cd.load(name)
    data = df if variant == "real" else cd.null_copy(df, name)
    hide = arm == "agent_hidden"
    if hide:
        data = cd.hidden(data, name)
    run_dir = Path(outdir) / "runs" / f"{name}_{variant}_{arm}_{rep}"
    t0, err, specs, extra, u = time.perf_counter(), None, [], {}, None
    try:
        if arm in AGENT_ARMS:
            cfg = wide.WideConfig(model=model, effort=effort, unchecked=(arm == "agent_unchecked"))
            client = FakeClient(cfg.max_nominations) if fake else None
            if client is None:
                from patternagent.agent.client import make_client
                client = make_client()
            cache = CACHE / f"{name}_{variant}{'_hidden' if hide else ''}.json"
            r = wide.run_wide_agent(TableAdapter(), data, client, cfg, run_dir, screen_cache=cache)
            specs = [c["spec"] for c in r["confirmed"]]
            extra = {"n_focused": r["n_focused"], "confirmed_tests": [c["test"] for c in r["confirmed"]],
                     "nominated": [x["test"] for x in r["nominated"]],
                     "descriptions": [c.get("description") for c in r["confirmed"]],
                     "summary": r.get("summary")}
            u = usage_of(run_dir)
        elif arm == "standard_bonf":
            s = standard_bonf(data)
            specs = s["confirmed_specs"]
            extra = {"m": s["m"]}
        else:
            raise ValueError(arm)
    except Exception as e:  # recorded, never silently dropped
        err = f"{type(e).__name__}: {e}"
    real = variant == "real"
    score = {w: hits(specs, cd.known_pairs(name, w, hide, df)) if real else []
             for w in ("known", "definitional", "null")}
    return {"name": name, "variant": variant, "arm": arm, "rep": rep, "error": err,
            "secs": round(time.perf_counter() - t0, 1), "n_confirmed": len(specs),
            "confirmed_specs": specs, "rediscovered": score["known"],
            "definitional_found": score["definitional"], "documented_null_claimed": score["null"],
            "n_known": len(cd.KNOWN[name]), "false_claims": None if real else len(specs),
            "usage": u, "cost_usd": round(cost(u, model), 4) if u else 0.0, **extra}


def summary(rows: list[dict]) -> str:
    from analyze_confirm import report
    return report(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    outdir = HERE / "results" / a.tag
    f = outdir / "results.jsonl"
    if a.summary:
        print(summary([json.loads(x) for x in f.open()]))
        return
    outdir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in f.open()] if f.exists() else []
    rows = [r for r in rows if not r["error"]]
    done = {(r["name"], r["variant"], r["arm"], r["rep"]) for r in rows}
    todo = [j for j in jobs(a.repeats, set(a.only.split(",")) if a.only else None) if j not in done]
    for j in todo:  # unfinished agent runs: set aside, not deleted
        d = outdir / "runs" / f"{j[0]}_{j[1]}_{j[2]}_{j[3]}"
        if d.exists():
            d.rename(d.with_name(d.name + f".stopped{int(time.time())}"))
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    (outdir / "meta.json").write_text(json.dumps({"commit": commit, **vars(a),
                                                  "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    print(f"{a.tag}: {len(rows)} done, {len(todo)} to run", flush=True)
    spent = sum(r["cost_usd"] for r in rows)
    with ProcessPoolExecutor(a.workers, initializer=_exit_with_parent) as ex, f.open("a") as out:
        futs = [ex.submit(job, *j, str(outdir), a.model, a.effort, a.fake) for j in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            rows.append(r)
            out.write(json.dumps(r) + "\n")
            out.flush()
            spent += r["cost_usd"]
            if r["error"]:
                print(f"ERROR {r['name']} {r['variant']} {r['arm']} {r['rep']}: {r['error']}", flush=True)
            print(f"  {i}/{len(todo)} {time.strftime('%H:%M')} ${spent:.2f}", flush=True)
            if spent > MAX_COST:
                print(f"cost cap ${MAX_COST} passed; stopping", flush=True)
                for fu2 in futs:
                    fu2.cancel()
                break
    print(summary(rows))


if __name__ == "__main__":
    main()
