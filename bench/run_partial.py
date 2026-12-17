"""Partial-null controls on the confirmatory tables (plan: bench/PARTIAL_NULL_PLAN.md).

Each of the 22 confirmatory tables is copied with a fixed, seeded half of its columns
shuffled, each independently; the other columns keep their rows, so the real structure among
them survives. A claim whose null is true by construction is false (see `false_claims`). The
agent runs exactly as in confirm-v1 (bench/run_confirm.py job, unchanged); only the data copy
differs.

Usage:  python bench/run_partial.py TAG [--workers N] [--fake]
        python bench/run_partial.py TAG --summary"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import confirm_data as cd  # noqa: E402
import run_confirm as rc  # noqa: E402
from real_data import ROW, sides  # noqa: E402
from run_agent_bench import _exit_with_parent  # noqa: E402

MAX_COST = 15.0
REPEATS = 3


def shuffled_cols(df: pd.DataFrame, name: str) -> list[str]:
    """A seeded half of the columns (rounded down, at least one)."""
    cols = list(df.columns)
    k = max(1, len(cols) // 2)
    pick = np.random.default_rng(cd._h(f"partial-cols|{name}")).permutation(len(cols))[:k]
    return sorted(cols[i] for i in pick)


def partial_copy(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """The shuffled columns permuted independently; the others left as they are."""
    rng = np.random.default_rng(cd._h(f"partial|{name}"))
    out = df.copy()
    for c in shuffled_cols(df, name):
        out[c] = df[c].to_numpy()[rng.permutation(len(df))]
    return out


def _used(spec: dict) -> set:
    if spec.get("type") == "dependence":
        return set(spec["x"]) | {spec["y"]}
    used = set()
    for st in spec["transform"]["steps"]:
        for k in ("by", "on", "keep", "cols", "col"):
            v = st.get("params", {}).get(k)
            if v:
                used |= set(v if isinstance(v, list) else [v])
    p = spec["null"].get("params", {})
    used |= set(p.get("cols") or ([p["col"]] if "col" in p else []))
    return used


def verdict(spec: dict, S: set) -> str:
    """'false' when the test's null is true by construction, else 'unscored'.
    Dependence test of y on x: false if y is shuffled, or every x is shuffled (a test against
    row position counts as false only if y is shuffled). Compression test: false if every
    column its null permutes is shuffled, or, for a test with no two sides, if every column it
    uses is shuffled. A shuffled column is independent of all others and of row order."""
    if spec.get("type") == "dependence":
        x = set(spec["x"])
        if spec["y"] in S:
            return "false"
        if x != {ROW} and x <= S:
            return "false"
        return "unscored"
    sd = sides(spec)
    if sd is not None:
        return "false" if set(sd[1]) <= S else "unscored"
    u = _used(spec) - {ROW}
    return "false" if u and u <= S else "unscored"


def job(name, arm, rep, outdir, model, effort, fake) -> dict:
    cd.null_copy = partial_copy          # the only change: which copy the agent gets
    rc.CACHE = HERE / "results" / "partial_screen_cache"
    rc.CACHE.mkdir(parents=True, exist_ok=True)
    r = rc.job(name, "partial", arm, rep, outdir, model, effort, fake)
    S = set(shuffled_cols(cd.load(name), name))
    v = [verdict(s, S) for s in r["confirmed_specs"]]
    mixed = sum(1 for s in r["confirmed_specs"] if s.get("type") == "dependence"
                and set(s["x"]) & S and not set(s["x"]) <= S and s["y"] not in S)
    r.update({"shuffled": sorted(S), "verdicts": v, "false_claims": v.count("false"),
              "mixed_joint": mixed, "rediscovered": [], "definitional_found": [],
              "documented_null_claimed": []})
    return r


def jobs() -> list[tuple]:
    out = []
    for n in cd.NAMES:
        out.append((n, "standard_bonf", 0))
        out += [(n, "agent", r) for r in range(REPEATS)]
        out.append((n, "agent_unchecked", 0))
    return out


def summary(rows: list[dict]) -> str:
    from scipy.stats import beta, binomtest
    ok = [r for r in rows if not r["error"]]
    L = [f"jobs {len(ok)} ok, {len(rows) - len(ok)} errors, cost ${sum(r['cost_usd'] for r in rows):.2f}"]
    tabs = {}
    for arm in ("agent", "agent_unchecked", "standard_bonf"):
        sel = [r for r in ok if r["arm"] == arm]
        if not sel:
            continue
        runs = sum(1 for r in sel if r["false_claims"])
        t = {r["name"] for r in sel if r["false_claims"]}
        tabs[arm] = t
        nt = len({r["name"] for r in sel})
        hi_r = beta.ppf(0.95, runs + 1, len(sel) - runs) if runs < len(sel) else 1.0
        hi_t = beta.ppf(0.95, len(t) + 1, nt - len(t)) if len(t) < nt else 1.0
        L.append(f"{arm:16s} runs with a false claim {runs}/{len(sel)} (one-sided 95% bound "
                 f"{100 * hi_r:.1f}%), tables {len(t)}/{nt} (bound {100 * hi_t:.1f}%), false claims "
                 f"{sum(r['false_claims'] for r in sel)}, unscored claims "
                 f"{sum(r['verdicts'].count('unscored') for r in sel)}, mixed joint tests "
                 f"{sum(r['mixed_joint'] for r in sel)}")
    if "agent" in tabs and "agent_unchecked" in tabs:
        b = len(tabs["agent_unchecked"] - tabs["agent"])
        c = len(tabs["agent"] - tabs["agent_unchecked"])
        p = binomtest(b, b + c, 0.5, alternative="greater").pvalue if b + c else 1.0
        L.append(f"tables with a false claim, unchecked only {b}, checked only {c}; one-sided McNemar p {p:.2g}")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--workers", type=int, default=2)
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
    done = {(r["name"], r["arm"], r["rep"]) for r in rows}
    only = set(a.only.split(",")) if a.only else None
    todo = [j for j in jobs() if j not in done and (only is None or j[0] in only)]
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
                print(f"ERROR {r['name']} {r['arm']} {r['rep']}: {r['error']}", flush=True)
            print(f"  {i}/{len(todo)} {time.strftime('%H:%M')} ${spent:.2f}", flush=True)
            if spent > MAX_COST:
                print(f"cost cap ${MAX_COST} passed; stopping", flush=True)
                for fu2 in futs:
                    fu2.cancel()
                break
    print(summary(rows))


if __name__ == "__main__":
    main()
