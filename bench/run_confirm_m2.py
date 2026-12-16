"""Second-model replication of the confirmatory study (plan: bench/CONFIRM_M2_PLAN.md, frozen
at tag confirm-m2-v1). Usage:
    python bench/run_confirm_m2.py TAG [--workers N] [--model ID]
    python bench/run_confirm_m2.py TAG --summary
The same 22 tables, null controls, splits, screens, prompts, tools and held-out check as
confirm-v1 (bench/run_confirm.py job, unchanged); only the model differs, reached through
OpenRouter (src/patternagent/agent/openrouter_client.py). Arms: agent x3 on every table and
control, agent_unchecked x1 on every control. The standard script is model-free and is taken
from confirm-v1."""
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
import run_confirm  # noqa: E402
from run_agent_bench import _exit_with_parent  # noqa: E402

MODEL = "deepseek/deepseek-v4-pro-0813"
MAX_COST = 30.0


def jobs() -> list[tuple]:
    out = []
    for n in cd.NAMES:
        for v in ("real", "null"):
            out += [(n, v, "agent", r) for r in range(3)]
            if v == "null":
                out.append((n, v, "agent_unchecked", 0))
    return out


def run_cost(run_dir: Path) -> float:
    tr = run_dir / "trace.jsonl"
    if not tr.exists():
        return 0.0
    tot = 0.0
    for line in tr.open(encoding="utf-8"):
        e = json.loads(line)
        if e["kind"] == "api_call":
            tot += float((e.get("usage") or {}).get("cost_usd") or 0.0)
    return tot


def job(name, variant, arm, rep, outdir, model, effort) -> dict:
    import patternagent.agent.client as pc
    from patternagent.agent.openrouter_client import make_openrouter_client
    pc.make_client = make_openrouter_client  # the only change: which model answers
    r = run_confirm.job(name, variant, arm, rep, outdir, model, effort, False)
    r["cost_usd"] = round(run_cost(Path(outdir) / "runs" / f"{name}_{variant}_{arm}_{rep}"), 4)
    r["model"] = model
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    outdir = HERE / "results" / a.tag
    f = outdir / "results.jsonl"
    if a.summary:
        from analyze_confirm_m2 import report
        print(report([json.loads(x) for x in f.open()]))
        return
    outdir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in f.open()] if f.exists() else []
    rows = [r for r in rows if not r["error"]]
    done = {(r["name"], r["variant"], r["arm"], r["rep"]) for r in rows}
    todo = [j for j in jobs() if j not in done]
    for j in todo:  # unfinished runs: set aside, not deleted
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
        futs = [ex.submit(job, *j, str(outdir), a.model, a.effort) for j in todo]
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
    from analyze_confirm_m2 import report
    print(report(rows))


if __name__ == "__main__":
    main()
