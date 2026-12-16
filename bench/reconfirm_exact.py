"""Sensitivity analysis for eval-v1: redo only the held-out
confirmation with finite-sample valid p-values (Monte Carlo permutation p for both coders,
Bonferroni over the coders, no Gaussian tail). No model calls. Usage:
    python bench/reconfirm_exact.py ARM [--workers N]     ARM: survey | eval_agent_r1 | ...
    python bench/reconfirm_exact.py --summary
Agent and placebo arms: the candidates (fitted transforms, nulls, exploration coder) are read
from each run's ledger; the held-out part is rebuilt and checked against the run's split lock.
Survey arm: the deterministic survey is rerun with exact confirmation (exploration identical).
Writes bench/results/exact_ARM/results.jsonl (appends; reruns skip finished datasets)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
sys.path.insert(0, str(HERE))
import run_compare as rc  # noqa: E402
import table_criteria as tc  # noqa: E402

ALPHA, MULT, BMIN, SEED = 0.01, 2, 500, 1  # confirmation seed = cfg.seed + 1, as in the runs
ARMS = ["survey", "eval_agent_r1", "eval_agent_r2", "eval_agent_r3", "eval_placebo_r1"]


def job(arm: str, plant: str, strength: float, rep: int) -> dict:
    from patternagent.adapters.table import TableAdapter
    from patternagent.core.null import evaluate_exact, p_value
    from patternagent.core.spec import NullSpec, TransformSpec
    from patternagent.core.split import make_split
    from patternagent.survey import run_survey

    ad = TableAdapter()
    data, truth, _ = rc.dataset(plant, strength, rep)
    t0 = time.perf_counter()
    if arm == "survey":
        out = run_survey(ad, data, exact_confirm=True)
        k = len(out.candidates)
        conf = [{"transform": c.candidate.transform, "null": c.candidate.null} for c in out.confirmed]
    else:
        rd = RES / arm / "runs" / f"{plant}_{strength}_{rep}"
        led = [json.loads(line) for line in (rd / "ledger.jsonl").open(encoding="utf-8")]
        lock = json.loads((rd / "split_lock.json").read_text())
        _, heldout, newlock = make_split(ad, data, lock["heldout_frac"], lock["seed"])
        # The lock's hashes cannot be compared across processes (text columns were hashed by
        # pointer before the 2026-12-11 fix), so the held-out part is checked by content: each
        # candidate's real-data code length must equal the one the run recorded.
        if newlock.n_heldout != lock["n_heldout"]:
            raise RuntimeError(f"held-out size differs from the run's lock: {rd}")
        cands = [e for e in led if e["stage"] == "confirm"]
        k = len(cands)
        conf = []
        if k:
            thr = ALPHA / k
            B = max(BMIN, math.ceil(MULT * 2 * k / ALPHA))  # 2 coders, as in confirm(exact=True)
            for c in cands:
                h = evaluate_exact(ad, TransformSpec.from_dict(c["transform"]), NullSpec.from_dict(c["null"]),
                                   heldout, coders=("markov", "local"), n=B,
                                   threshold=thr, seed=SEED, compressor=c["compressor"])
                for cd, st in h.per_coder.items():
                    rec = c["per_coder"][cd]["real_bits"]
                    if abs(st["real_bits"] - rec) > 1e-6 * max(1.0, abs(rec)):
                        raise RuntimeError(f"held-out content differs from the run ({cd}: {st['real_bits']} vs {rec}): {rd}")
                if h.bits_saved > 0 and p_value(h) <= thr:
                    conf.append({"transform": c["transform"], "null": c["null"]})
    return {"arm": arm, "plant": plant, "strength": strength, "rep": rep, "truth": truth,
            "n_candidates": k, "secs": round(time.perf_counter() - t0, 2),
            "confirmed_specs": conf, **tc.score_dataset(plant, truth, conf)}


def run(arm: str, workers: int) -> None:
    outdir = RES / f"exact_{arm}"
    outdir.mkdir(parents=True, exist_ok=True)
    res = outdir / "results.jsonl"
    done = set()
    if res.exists():
        done = {(r["plant"], r["strength"], r["rep"]) for r in map(json.loads, res.open())}
    jobs = [j for j in rc.eval_jobs() if j not in done]
    print(f"exact {arm}: {len(done)} done, {len(jobs)} to run", flush=True)
    with ProcessPoolExecutor(workers, initializer=rc._exit_with_parent) as ex, res.open("a") as f:
        futs = [ex.submit(job, arm, *j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fu.result()) + "\n")
            f.flush()
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}", flush=True)


def summary() -> None:
    from scipy.stats import binomtest
    keys = rc.eval_jobs()
    plant_keys = [k for k in keys if k[0] in rc.tp.PLANTS]

    def load(path):
        if not path.exists():
            return None
        rows = {(r["plant"], r["strength"], r["rep"]): r for r in map(json.loads, path.open())}
        return rows if len(rows) >= len(keys) else None

    old = {"survey": load(RES / "table_run2" / "results.jsonl")}
    for a in ARMS[1:]:
        old[a] = load(RES / a / "results.jsonl")
    new = {a: load(RES / f"exact_{a}" / "results.jsonl") for a in ARMS}
    print("Sensitivity: held-out confirmation redone with finite-sample valid p-values\n")
    print(f"{'arm':18s}{'detected old->new':>20s}{'false-claim sets old->new':>28s}{'noise FA new':>14s}")
    for a in ARMS:
        if not new[a] or not old[a]:
            print(f"{a:18s}  (not complete)")
            continue
        d0 = sum(old[a][k]["detected"] for k in keys)
        d1 = sum(new[a][k]["detected"] for k in keys)
        f0 = sum(old[a][k]["any_false"] for k in keys)
        f1 = sum(new[a][k]["any_false"] for k in keys)
        fa = sum(new[a][k]["any_false"] for k in keys if k[0] in rc.tp.NOISE)
        print(f"{a:18s}{d0:>10d} -> {d1:<6d}{f0:>16d} -> {f1:<8d}{fa:>12d}")
    if new["survey"]:
        print("\nOutcome 1 recomputed (agent vs survey, both with exact confirmation)")
        for a in ARMS[1:]:
            if not new[a]:
                continue
            g = sum(1 for k in plant_keys if new[a][k]["detected"] and not new["survey"][k]["detected"])
            lo = sum(1 for k in plant_keys if new["survey"][k]["detected"] and not new[a][k]["detected"])
            p = binomtest(g, g + lo, 0.5).pvalue if g + lo else 1.0
            print(f"  {a}: gain {g}, loss {lo}, McNemar p = {p:.3g}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", nargs="?", choices=ARMS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary()
    else:
        for arm in ([a.arm] if a.arm else ARMS):
            run(arm, a.workers)
        summary()
