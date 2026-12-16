"""WP2 comparison runner (plan: bench/COMPARE_PLAN.md). No model calls. Usage:
    python bench/run_compare.py ARM [--workers N] [--limit K]
ARM is `exhaustive` or `screen_<kind>` (kind: linear, rank, dcor, hsic, mi). Runs the 312
evaluation datasets (plant reps 3-9, noise reps 6-39) into bench/results/compare_ARM/,
appending; rerunning skips finished datasets."""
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

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import table_criteria as tc  # noqa: E402
import table_plants as tp  # noqa: E402

KINDS = ("linear", "rank", "dcor", "hsic", "mi")
ARMS = ("exhaustive",) + tuple(f"screen_{k}" for k in KINDS)


def eval_jobs() -> list[tuple[str, float, int]]:
    jobs = [(p, 0.0, r) for p in tp.NOISE for r in range(6, 40)]
    jobs += [(p, s, r) for p in tp.PLANTS for s in tp.STRENGTHS[p] for r in range(3, 10)]
    return jobs


def dataset(plant: str, strength: float, rep: int):
    seed = zlib.crc32(f"table|{plant}|{strength}|{rep}".encode())
    data, truth = {**tp.NOISE, **tp.PLANTS}[plant](strength, np.random.default_rng(seed))
    return data, truth, seed


def score_claims(plant: str, truth: dict, claims: list) -> dict:
    """table_criteria.score_dataset on (kind, arg) claims, plus the secondary `loose`
    detection: for grouping targets, a true link inside the planted set also counts."""
    target = tc.TARGET[plant]
    planted = frozenset(truth["planted"] or ())
    false, detected, loose = [], False, False
    for kind, arg in claims:
        if not tc.is_true(kind, arg, truth):
            false.append(kind)
            continue
        if kind == target and tc._hits_planted(kind, arg, truth):
            detected = loose = True
        elif target == "grouping" and kind == "link" and arg <= planted:
            loose = True
    return {"detected": detected, "detected_loose": loose, "false_claims": sorted(set(false)),
            "any_false": bool(false), "claims": sorted({k for k, _ in claims})}


EARLY_STOP = True  # same decisions, fewer shuffles on hopeless tests (COMPARE_PLAN change 1)


def job(arm: str, plant: str, strength: float, rep: int, early_stop: bool = EARLY_STOP) -> dict:
    from patternagent.adapters.table import TableAdapter
    import baselines

    data, truth, seed = dataset(plant, strength, rep)
    t0 = time.perf_counter()
    if arm == "exhaustive":
        from patternagent.survey import run_survey
        s = run_survey(TableAdapter(), data, battery_fn=baselines.exhaustive_battery,
                       early_stop=early_stop).summary()
        specs = [{"transform": c["transform"], "null": c["null"]} for c in s["confirmed"]]
        claims = [tc.claim_of(c["transform"], c["null"]) for c in specs]
        extra = {"n_tests": s["n_tests"], "n_candidates": s["n_candidates"],
                 "confirmed_specs": specs, "confirmed_labels": [c["label"] for c in s["confirmed"]]}
    else:
        s = baselines.run_screen(TableAdapter(), data, arm.removeprefix("screen_"), early_stop=early_stop)
        claims = [baselines.screen_claim(c) for c in s["confirmed"]]
        extra = {"n_tests": s["n_tests"], "n_candidates": s["n_candidates"],
                 "confirmed": s["confirmed"]}
    return {"arm": arm, "plant": plant, "strength": strength, "rep": rep, "data_seed": seed,
            "truth": truth, "secs": round(time.perf_counter() - t0, 2),
            **score_claims(plant, truth, claims), **extra}


def _exit_with_parent() -> None:
    """Pool initializer: a worker exits when the main process dies (no orphans)."""
    import multiprocessing as mp
    import threading
    parent = mp.parent_process()
    if parent is not None:
        threading.Thread(target=lambda: (parent.join(), os._exit(1)), daemon=True).start()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=ARMS)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="only the first K datasets (smoke test)")
    ap.add_argument("--tag", default="", help="results folder name (default compare_ARM)")
    a = ap.parse_args()
    outdir = HERE / "results" / (a.tag or f"compare_{a.arm}")
    outdir.mkdir(parents=True, exist_ok=True)
    res = outdir / "results.jsonl"
    done = set()
    if res.exists():
        done = {(r["plant"], r["strength"], r["rep"]) for r in map(json.loads, res.open())}
    jobs = [j for j in eval_jobs() if j not in done]
    if a.limit:
        jobs = jobs[: a.limit]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=HERE).stdout.strip())
    with (outdir / "meta.jsonl").open("a") as f:
        f.write(json.dumps({"commit": commit, "dirty": dirty, "arm": a.arm, "n_jobs": len(jobs),
                            "already_done": len(done), "started": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
    print(f"{a.arm}: {len(done)} done, {len(jobs)} to run, {a.workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, initializer=_exit_with_parent) as ex, res.open("a") as f:
        futs = [ex.submit(job, a.arm, *j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 20 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
