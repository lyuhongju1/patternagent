"""Step 4: the agent on real data (plan: bench/REAL_PLAN.md). Usage:
    python bench/run_real.py TAG [--workers N] [--repeats R] [--fake] [--only NAME,...]
    python bench/run_real.py TAG --summary
Jobs: for each of the six tables (bench/real_data.py) and its null control,
  agent            the wide-v1 agent with held-out confirmation, R repeats
  fixed_triangle   the scripted comparator of wide-v1 (top 10 plus triangle tests), once
and on the null controls only,
  agent_unchecked  the same agent with no held-out check (bench/UNCHECKED_PLAN.md), R repeats.
On real tables the outcome is which known findings were rediscovered; on null controls every
claim is false."""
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
import real_data as rd  # noqa: E402
from run_agent_bench import _exit_with_parent, cost, usage_of  # noqa: E402
from run_wide import FakeClient  # noqa: E402

CACHE = HERE / "results" / "real_screen_cache"
MAX_COST = 15.0


def jobs(repeats: int, only=None) -> list[tuple]:
    out = []
    for n in rd.NAMES:
        if only and n not in only:
            continue
        for v in ("real", "null"):
            out.append((n, v, "fixed_triangle", 0))
            out += [(n, v, "agent", r) for r in range(repeats)]
            if v == "null":
                out += [(n, v, "agent_unchecked", r) for r in range(repeats)]
    return out


def job(name, variant, arm, rep, outdir, model, effort, fake) -> dict:
    from patternagent.adapters.table import TableAdapter
    from patternagent.agent import wide

    df = rd.load(name)
    data = df if variant == "real" else rd.null_copy(df, name)
    ad = TableAdapter()
    cache = CACHE / f"{name}_{variant}.json"
    cfg = wide.WideConfig(model=model, effort=effort, unchecked=(arm == "agent_unchecked"))
    run_dir = Path(outdir) / "runs" / f"{name}_{variant}_{arm}_{rep}"
    t0, err, specs, extra, u = time.perf_counter(), None, [], {}, None
    try:
        if arm in ("agent", "agent_unchecked"):
            if fake:
                client = FakeClient(cfg.max_nominations)
            else:
                from patternagent.agent.client import make_client
                client = make_client()
            r = wide.run_wide_agent(ad, data, client, cfg, run_dir, screen_cache=cache)
            specs = [c["spec"] for c in r["confirmed"]]
            extra = {"n_focused": r["n_focused"], "confirmed_tests": [c["test"] for c in r["confirmed"]],
                     "nominated": [n["test"] for n in r["nominated"]],
                     "descriptions": [c.get("description") for c in r["confirmed"]],
                     "summary": r.get("summary")}
            u = usage_of(run_dir)
        elif arm == "fixed_triangle":
            outs = wide.run_fixed_all(ad, data, cfg, cache)
            specs = [c["spec"] for c in outs["fixed_triangle"]["confirmed"]]
        else:
            raise ValueError(arm)
    except Exception as e:  # recorded, never silently dropped
        err = f"{type(e).__name__}: {e}"
    hits = rd.rediscovered(name, specs) if variant == "real" else []
    return {"name": name, "variant": variant, "arm": arm, "rep": rep, "error": err,
            "secs": round(time.perf_counter() - t0, 1), "n_confirmed": len(specs),
            "confirmed_specs": specs, "rediscovered": hits, "n_known": len(rd.KNOWN[name]),
            "false_claims": len(specs) if variant == "null" else None,
            "usage": u, "cost_usd": round(cost(u, model), 4) if u else 0.0, **extra}


def summary(rows: list[dict]) -> str:
    from scipy.stats import beta
    L = []
    for arm in ("agent", "fixed_triangle", "agent_unchecked"):
        rs = [r for r in rows if r["arm"] == arm and not r["error"]]
        real = [r for r in rs if r["variant"] == "real"]
        null = [r for r in rs if r["variant"] == "null"]
        if real:
            found = sum(len(r["rediscovered"]) for r in real)
            known = sum(r["n_known"] for r in real)
            L.append(f"{arm:16s} real: known findings rediscovered {found}/{known} "
                     f"({100 * found / known:.0f}%) over {len(real)} runs; other confirmed "
                     f"claims {sum(r['n_confirmed'] for r in real)} in total")
        if null:
            x, n = sum(1 for r in null if r["n_confirmed"] > 0), len(null)
            hi = beta.ppf(0.975, x + 1, n - x) if x < n else 1.0
            L.append(f"{arm:16s} null controls: runs with a false claim {x}/{n} "
                     f"(upper 95% {100 * hi:.0f}%), false claims {sum(r['n_confirmed'] for r in null)}")
    L.append("per table (rediscovered / known, per run):")
    for n in rd.NAMES:
        cells = []
        for arm in ("agent", "fixed_triangle"):
            rs = [r for r in rows if r["name"] == n and r["arm"] == arm and r["variant"] == "real"
                  and not r["error"]]
            cells.append(f"{arm} " + ",".join(f"{len(r['rediscovered'])}/{r['n_known']}" for r in
                                               sorted(rs, key=lambda r: r["rep"])))
        nl = [r for r in rows if r["name"] == n and r["variant"] == "null" and not r["error"]]
        cells.append("null " + ",".join(f"{r['arm'][:9]}:{r['n_confirmed']}" for r in nl))
        L.append(f"  {n:9s} " + " | ".join(cells))
    L.append(f"errors {sum(1 for r in rows if r['error'])}  cost ${sum(r['cost_usd'] for r in rows):.2f}")
    return "\n".join(L)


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
