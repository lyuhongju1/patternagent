"""Run the fixed survey on the planted benchmark. Usage:
    python bench/run_bench.py TAG [--shape sequence|table] [--reps 10] [--noise-reps 40]
                              [--workers N]
Writes bench/results/TAG/results.jsonl and prints the tables."""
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
import criteria  # noqa: E402
import plants  # noqa: E402
import table_criteria  # noqa: E402
import table_plants  # noqa: E402

SHAPES = {"sequence": (plants, criteria), "table": (table_plants, table_criteria)}
NOISE, PLANTS, STRENGTHS = plants.NOISE, plants.PLANTS, plants.STRENGTHS


def _use(shape: str) -> None:
    global NOISE, PLANTS, STRENGTHS
    pl, _ = SHAPES[shape]
    NOISE, PLANTS, STRENGTHS = pl.NOISE, pl.PLANTS, pl.STRENGTHS


def _adapter(shape: str):
    if shape == "sequence":
        from patternagent.adapters.sequence import SequenceAdapter
        return SequenceAdapter()
    from patternagent.adapters.table import TableAdapter
    return TableAdapter()


def job(shape: str, plant: str, strength: float, rep: int) -> dict:
    from patternagent.survey import run_survey

    pl, cr = SHAPES[shape]
    gen = {**pl.NOISE, **pl.PLANTS}[plant]
    # sequence seeds keep their original form so earlier runs stay reproducible
    key = f"{plant}|{strength}|{rep}" if shape == "sequence" else f"table|{plant}|{strength}|{rep}"
    seed = zlib.crc32(key.encode())
    data, truth = gen(strength, np.random.default_rng(seed))
    t0 = time.perf_counter()
    out = run_survey(_adapter(shape), data)
    s = out.summary()
    return {"plant": plant, "strength": strength, "rep": rep, "data_seed": seed,
            "truth": truth, "secs": round(time.perf_counter() - t0, 2),
            **cr.score_dataset(plant, truth, s["confirmed"]), "survey": s}


def tables(rows: list[dict]) -> str:
    out = []
    noise = [r for r in rows if r["plant"] in NOISE]
    if noise:
        out.append("False alarms on noise (any confirmed claim)")
        for p in NOISE:
            rs = [r for r in noise if r["plant"] == p]
            if rs:
                k = sum(r["any_false"] for r in rs)
                out.append(f"  {p:14s} {k}/{len(rs)}")
    out.append("")
    out.append(f"{'plant':10s}{'strength':>9s}{'detected':>10s}{'false':>8s}  false kinds")
    for p in PLANTS:
        for s in STRENGTHS[p]:
            rs = [r for r in rows if r["plant"] == p and r["strength"] == s]
            if not rs:
                continue
            d = sum(r["detected"] for r in rs)
            f = sum(r["any_false"] for r in rs)
            kinds = sorted({k for r in rs for k in r["false_claims"]})
            out.append(f"{p:10s}{s:9.2f}{d:>6d}/{len(rs):<3d}{f:>5d}/{len(rs):<3d} {','.join(kinds)}")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--shape", choices=sorted(SHAPES), default="sequence")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--noise-reps", type=int, default=40)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    _use(a.shape)
    outdir = HERE / "results" / a.tag
    outdir.mkdir(parents=True, exist_ok=False)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            cwd=HERE).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                                text=True, cwd=HERE).stdout.strip())
    (outdir / "meta.json").write_text(json.dumps(
        {"commit": commit, "dirty": dirty, "shape": a.shape, "reps": a.reps, "noise_reps": a.noise_reps,
         "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    jobs = [(a.shape, p, 0.0, r) for p in NOISE for r in range(a.noise_reps)]
    jobs += [(a.shape, p, s, r) for p in PLANTS for s in STRENGTHS[p] for r in range(a.reps)]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex, (outdir / "results.jsonl").open("w") as f:
        futs = [ex.submit(job, *j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 25 == 0:
                print(f"{i}/{len(jobs)} done", flush=True)
    txt = tables(rows)
    (outdir / "tables.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
