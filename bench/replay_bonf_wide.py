"""Same head-to-head as bench/replay_bonf.py, on the wide-v1 synthetic tables (planted links of
graded strength, and noise tables). No model calls.

Each wide-v1 agent run's nominated tests are judged again on all 2000 rows at alpha / m, where
m counts every test the run looked at (compression survey, the 820-test dcor screen, the
agent's focused tests). With m near 900 a finite-sample valid permutation p would need about
10^5 shuffles per passing test, which is days of CPU here, so this replay uses the
exploration-style p (500 shuffles, Gaussian tail when no shuffle beats the real value). That
is an approximation and slightly favours this guard if the null tail is heavier than
Gaussian. Scored with the frozen wide-v1 criteria (wide_criteria.score_dataset).

Waits until the real-table replay (bench/replay_bonf.py) has all 36 runs, so the two never
share the CPU. Usage:
    python bench/replay_bonf_wide.py [--workers N]
    python bench/replay_bonf_wide.py --summary
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "results" / "wide_agent"
CACHE = HERE / "results" / "wide_screen_cache"
OUT = HERE / "results" / "replay_bonf_wide"
WAIT_FOR = HERE / "results" / "replay_bonf" / "results.jsonl"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

ALPHA = 0.01
N_SHUF = 500
SEED = 13


def runs() -> list[dict]:
    rows = [json.loads(l) for l in (SRC / "results.jsonl").open()]
    return [r for r in rows if not r.get("error")]


def job(row: dict) -> dict:
    import wide_criteria as wc
    from patternagent.adapters.table import TableAdapter
    from patternagent.core.dependence import DepSpec, evaluate_dep
    from patternagent.core.null import evaluate, p_value
    from patternagent.core.spec import NullSpec, TransformSpec
    from run_wide import dataset

    plant, strength, rep = row["plant"], row["strength"], row["rep"]
    tag = f"{plant}_{strength}_{rep}"
    ledger = [json.loads(l) for l in (SRC / "runs" / tag / "ledger.jsonl").open()]
    screen = json.loads((CACHE / f"{tag}.json").read_text())["results"]
    looked = [e for e in ledger if e.get("stage") in ("survey", "focused")]
    m = len(looked) + len(screen)
    thr = ALPHA / m
    by_label = {}
    for e in looked:
        lab = e["label"] if "label" in e else e["transform_label"] + " | " + e["null_label"]
        by_label.setdefault(lab, e)
    for e in screen:
        by_label.setdefault(e["label"], e)

    data, truth, _ = dataset(plant, strength, rep)
    ad = TableAdapter()
    t0 = time.perf_counter()
    tests, claimed = [], []
    for lab in row.get("nominated", []):
        e = by_label.get(lab)
        if e is None:
            tests.append({"test": lab, "error": "not in ledger"})
            continue
        if "spec" in e:
            sp = DepSpec.of(e["spec"]["kind"], e["spec"]["x"], e["spec"]["y"])
            r = evaluate_dep(sp, data, n=N_SHUF, seed=SEED, stage="replay")
            p, eff = r.p, r.excess
            spec = {"type": "dependence", **e["spec"]}
        else:
            r = evaluate(ad, TransformSpec.from_dict(e["transform"]), NullSpec.from_dict(e["null"]),
                         data, n=N_SHUF, seed=SEED)
            p, eff = p_value(r), r.bits_saved
            spec = {"type": "compression", "transform": e["transform"], "null": e["null"]}
        ok = bool(eff > 0 and p <= thr)
        tests.append({"test": lab, "p": p, "effect": eff, "claimed": ok})
        if ok:
            claimed.append(spec)
    sc = wc.score_dataset(plant, truth, claimed)
    return {"plant": plant, "strength": strength, "rep": rep, "m": m, "threshold": thr,
            "tests": tests, "n_claimed_bonf": len(claimed),
            "bonf": {k: sc[k] for k in ("detected", "detected_loose", "any_false", "false_claims")},
            "heldout": {k: row.get(k) for k in ("detected", "detected_loose", "any_false",
                                                "false_claims")},
            "secs": round(time.perf_counter() - t0, 1)}


def summary() -> None:
    from scipy.stats import binomtest
    rows = [json.loads(l) for l in (OUT / "results.jsonl").open()]
    pl = [r for r in rows if not r["plant"].startswith("noise")]
    no = [r for r in rows if r["plant"].startswith("noise")]
    print(f"wide-v1 replay: {len(pl)} planted, {len(no)} noise runs")
    for key in ("detected", "detected_loose"):
        h = sum(bool(r["heldout"][key]) for r in pl)
        b = sum(bool(r["bonf"][key]) for r in pl)
        ho = sum(bool(r["heldout"][key]) and not r["bonf"][key] for r in pl)
        bo = sum(bool(r["bonf"][key]) and not r["heldout"][key] for r in pl)
        p = binomtest(ho, ho + bo).pvalue if ho + bo else 1.0
        print(f"  {key:15s} held-out {h}/{len(pl)}  correct-for-all {b}/{len(pl)}   "
              f"only held-out {ho}, only correct-for-all {bo}, exact McNemar p = {p:.3g}")
    for grp, rs in (("planted", pl), ("noise", no)):
        print(f"  {grp}: datasets with a false claim  held-out "
              f"{sum(bool(r['heldout']['any_false']) for r in rs)}  correct-for-all "
              f"{sum(bool(r['bonf']['any_false']) for r in rs)}")
    by = {}
    for r in pl:
        k = (r["plant"], r["strength"])
        a = by.setdefault(k, [0, 0, 0])
        a[0] += 1
        a[1] += bool(r["heldout"]["detected"])
        a[2] += bool(r["bonf"]["detected"])
    print("  per plant and strength (n, held-out detected, correct-for-all detected):")
    for k in sorted(by):
        print(f"    {k[0]:10s} {k[1]:<5}  {by[k][0]}  {by[k][1]}  {by[k][2]}")
    print(f"  median m = {sorted(r['m'] for r in rows)[len(rows) // 2]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary()
        return
    while not WAIT_FOR.exists() or sum(1 for _ in WAIT_FOR.open()) < 36:
        time.sleep(60)
    OUT.mkdir(parents=True, exist_ok=True)
    resf = OUT / "results.jsonl"
    done = set()
    if resf.exists():
        done = {(r["plant"], r["strength"], r["rep"]) for r in map(json.loads, resf.open())}
    todo = [r for r in runs() if (r["plant"], r["strength"], r["rep"]) not in done]
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, r) for r in todo]
        for f in as_completed(futs):
            r = f.result()
            with resf.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(r["plant"], r["strength"], r["rep"], r["n_claimed_bonf"], r["secs"], "s",
                  flush=True)


if __name__ == "__main__":
    main()
