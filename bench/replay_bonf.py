"""Free head-to-head: the held-out check against the simple
guard "correct for every test looked at", replayed on the real_v1 agent runs. No model calls.

For each agent run (real tables and null controls) the agent's own nominated tests are judged
again, this time on the full table (no held-out part), each at alpha / m, where m counts every
test the run looked at: the compression survey, the pairwise dcor screen and the agent's
focused tests. p is a finite-sample valid Monte Carlo permutation p (compression: refit on
every shuffle, Bonferroni over the two coders; dependence: shuffles of y), with the fewest
shuffles that can reach alpha / m, stopping once a test can no longer pass.

This is a replay, not a fresh agent: a real agent under this guard would explore the full
table, not the exploration part. Usage:
    python bench/replay_bonf.py [--workers N]
    python bench/replay_bonf.py --summary
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "results" / "real_v1"
CACHE = HERE / "results" / "real_screen_cache"
OUT = HERE / "results" / "replay_bonf"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import real_data as rd  # noqa: E402

ALPHA = 0.01
SEED = 13


def runs() -> list[dict]:
    rows = [json.loads(l) for l in (SRC / "results.jsonl").open()]
    return [r for r in rows if r["arm"] == "agent" and not r.get("error")]


def job(row: dict) -> dict:
    from patternagent.adapters.table import TableAdapter
    from patternagent.core.dependence import DepSpec, evaluate_dep_exact
    from patternagent.core.spec import NullSpec, TransformSpec
    from wp3_addendum import valid_p

    name, variant, rep = row["name"], row["variant"], row["rep"]
    run_dir = SRC / "runs" / f"{name}_{variant}_agent_{rep}"
    ledger = [json.loads(l) for l in (run_dir / "ledger.jsonl").open()]
    screen = json.loads((CACHE / f"{name}_{variant}.json").read_text())["results"]
    looked = [e for e in ledger if e.get("stage") in ("survey", "focused")]
    m = len(looked) + len(screen)
    thr = ALPHA / m

    by_label = {}
    for e in looked:
        lab = e["label"] if "label" in e else e["transform_label"] + " | " + e["null_label"]
        by_label.setdefault(lab, e)
    for e in screen:
        by_label.setdefault(e["label"], e)

    df = rd.load(name)
    data = df if variant == "real" else rd.null_copy(df, name)
    ad = TableAdapter()
    t0 = time.perf_counter()
    out, claimed = [], []
    for lab in row.get("nominated", []):
        e = by_label.get(lab)
        if e is None:
            out.append({"test": lab, "error": "not in ledger"})
            continue
        if "spec" in e:  # dependence
            sp = DepSpec.of(e["spec"]["kind"], e["spec"]["x"], e["spec"]["y"])
            B = max(500, math.ceil(1 / thr))
            h = evaluate_dep_exact(sp, data, n=B, threshold=thr, seed=SEED, stage="replay")
            p, eff, drawn = h.p, h.excess, h.n_null
            spec = {"type": "dependence", **e["spec"]}
        else:
            ts, ns = TransformSpec.from_dict(e["transform"]), NullSpec.from_dict(e["null"])
            B = max(500, math.ceil(2 / thr))
            p, eff, drawn = valid_p(ad, ts, ns, data, n=B, threshold=thr, seed=SEED)
            spec = {"type": "compression", "transform": e["transform"], "null": e["null"]}
        ok = bool(eff > 0 and p <= thr)
        out.append({"test": lab, "p": p, "effect": eff, "shuffles": drawn, "claimed": ok})
        if ok:
            claimed.append(spec)
    held = row.get("confirmed_specs", [])
    res = {"name": name, "variant": variant, "rep": rep, "m": m, "threshold": thr,
           "n_nominated": len(row.get("nominated", [])), "tests": out,
           "n_claimed_bonf": len(claimed), "n_confirmed_heldout": len(held),
           "secs": round(time.perf_counter() - t0, 1)}
    if variant == "real":
        res["known_bonf"] = [list(p) for p in rd.rediscovered(name, claimed)]
        res["known_heldout"] = [list(p) for p in rd.rediscovered(name, held)]
        res["n_known"] = len(rd.KNOWN[name])
    return res


def summary() -> None:
    rows = [json.loads(l) for l in (OUT / "results.jsonl").open()]
    real = [r for r in rows if r["variant"] == "real"]
    null = [r for r in rows if r["variant"] == "null"]
    kb = sum(len(r["known_bonf"]) for r in real)
    kh = sum(len(r["known_heldout"]) for r in real)
    nk = sum(r["n_known"] for r in real)
    print(f"replay of real_v1 agent runs: {len(real)} real, {len(null)} null (of 18 + 18)")
    print(f"known findings  held-out check {kh}/{nk}   correct-for-all-looked {kb}/{nk}")
    print(f"claims on real  held-out {sum(r['n_confirmed_heldout'] for r in real)}   "
          f"correct-for-all {sum(r['n_claimed_bonf'] for r in real)}")
    print(f"null runs with a claim  held-out {sum(r['n_confirmed_heldout'] > 0 for r in null)}"
          f"   correct-for-all {sum(r['n_claimed_bonf'] > 0 for r in null)}")
    print(f"tests looked at per run: median m = {sorted(r['m'] for r in rows)[len(rows) // 2]}")
    for r in sorted(real, key=lambda r: (r["name"], r["rep"])):
        print(f"  {r['name']:9s} rep {r['rep']}  known held-out {len(r['known_heldout'])}"
              f"  bonf {len(r['known_bonf'])} / {r['n_known']}   m={r['m']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    resf = OUT / "results.jsonl"
    done = set()
    if resf.exists():
        done = {(r["name"], r["variant"], r["rep"]) for r in map(json.loads, resf.open())}
    todo = [r for r in runs() if (r["name"], r["variant"], r["rep"]) not in done]
    todo.sort(key=lambda r: r["variant"] != "null")  # nulls stop early, do them first
    if a.limit:
        todo = todo[: a.limit]
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, r) for r in todo]
        for f in as_completed(futs):
            r = f.result()
            with resf.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(r["name"], r["variant"], r["rep"], "claims", r["n_claimed_bonf"], r["secs"],
                  "s", flush=True)


if __name__ == "__main__":
    main()
