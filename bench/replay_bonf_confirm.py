"""Secondary outcome of bench/CONFIRM_PLAN.md: the "correct for every test looked at" replay
(method as in bench/replay_bonf.py) on the confirm-v1 agent and agent_hidden runs. Each run's
nominated tests are judged again on the full table at alpha / m, m = every test the run looked
at (survey, screen, focused), with finite-sample valid permutation p. A replay, not a fresh
agent. No model calls. Usage:
    python bench/replay_bonf_confirm.py [--workers N]
    python bench/replay_bonf_confirm.py --summary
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
SRC = HERE / "results" / "confirm_v1"
CACHE = HERE / "results" / "confirm_screen_cache"
OUT = HERE / "results" / "replay_bonf_confirm"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import confirm_data as cd  # noqa: E402

ALPHA = 0.01
SEED = 13
ARMS = ("agent", "agent_hidden")


def runs() -> list[dict]:
    rows = [json.loads(l) for l in (SRC / "results.jsonl").open()]
    return [r for r in rows if r["arm"] in ARMS and not r.get("error")]


def job(row: dict) -> dict:
    from patternagent.adapters.table import TableAdapter
    from patternagent.core.dependence import DepSpec, evaluate_dep_exact
    from patternagent.core.spec import NullSpec, TransformSpec
    from run_confirm import hits
    from wp3_addendum import valid_p

    name, variant, arm, rep = row["name"], row["variant"], row["arm"], row["rep"]
    hide = arm == "agent_hidden"
    run_dir = SRC / "runs" / f"{name}_{variant}_{arm}_{rep}"
    ledger = [json.loads(l) for l in (run_dir / "ledger.jsonl").open()]
    cache = CACHE / f"{name}_{variant}{'_hidden' if hide else ''}.json"
    screen = json.loads(cache.read_text())["results"]
    looked = [e for e in ledger if e.get("stage") in ("survey", "focused")]
    m = len(looked) + len(screen)
    thr = ALPHA / m
    by_label = {}
    for e in looked:
        lab = e["label"] if "label" in e else e["transform_label"] + " | " + e["null_label"]
        by_label.setdefault(lab, e)
    for e in screen:
        by_label.setdefault(e["label"], e)

    df = cd.load(name)
    data = df if variant == "real" else cd.null_copy(df, name)
    if hide:
        data = cd.hidden(data, name)
    ad = TableAdapter()
    t0 = time.perf_counter()
    out, claimed = [], []
    for lab in row.get("nominated", []):
        e = by_label.get(lab)
        if e is None:
            out.append({"test": lab, "error": "not in ledger"})
            continue
        if "spec" in e:
            sp = DepSpec.of(e["spec"]["kind"], e["spec"]["x"], e["spec"]["y"])
            h = evaluate_dep_exact(sp, data, n=max(500, math.ceil(1 / thr)), threshold=thr,
                                   seed=SEED, stage="replay")
            p, eff, drawn = h.p, h.excess, h.n_null
            spec = {"type": "dependence", **e["spec"]}
        else:
            ts, ns = TransformSpec.from_dict(e["transform"]), NullSpec.from_dict(e["null"])
            p, eff, drawn = valid_p(ad, ts, ns, data, n=max(500, math.ceil(2 / thr)),
                                    threshold=thr, seed=SEED)
            spec = {"type": "compression", "transform": e["transform"], "null": e["null"]}
        ok = bool(eff > 0 and p <= thr)
        out.append({"test": lab, "p": p, "effect": eff, "shuffles": drawn, "claimed": ok})
        if ok:
            claimed.append(spec)
    held = row.get("confirmed_specs", [])
    res = {"name": name, "variant": variant, "arm": arm, "rep": rep, "m": m, "threshold": thr,
           "tests": out, "n_claimed_bonf": len(claimed), "n_confirmed_heldout": len(held),
           "secs": round(time.perf_counter() - t0, 1)}
    if variant == "real":
        kp = cd.known_pairs(name, "known", hide, df)
        res["known_bonf"] = [list(p) for p in hits(claimed, kp)]
        res["known_heldout"] = [list(p) for p in hits(held, kp)]
        res["n_known"] = len(kp)
    return res


def summary() -> None:
    rows = [json.loads(l) for l in (OUT / "results.jsonl").open()]
    for arm in ARMS:
        rs = [r for r in rows if r["arm"] == arm]
        real = [r for r in rs if r["variant"] == "real"]
        null = [r for r in rs if r["variant"] == "null"]
        nk = sum(r["n_known"] for r in real)
        print(f"{arm}: {len(real)} real runs, {len(null)} null runs")
        print(f"  known, per run  held-out {sum(len(r['known_heldout']) for r in real)}/{nk}   "
              f"correct-for-all {sum(len(r['known_bonf']) for r in real)}/{nk}")
        print(f"  claims on real  held-out {sum(r['n_confirmed_heldout'] for r in real)}   "
              f"correct-for-all {sum(r['n_claimed_bonf'] for r in real)}")
        print(f"  null runs with a claim  held-out {sum(r['n_confirmed_heldout'] > 0 for r in null)}"
              f"   correct-for-all {sum(r['n_claimed_bonf'] > 0 for r in null)}")
    if rows:
        print(f"median m = {sorted(r['m'] for r in rows)[len(rows) // 2]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    resf = OUT / "results.jsonl"
    done = set()
    if resf.exists():
        done = {(r["name"], r["variant"], r["arm"], r["rep"]) for r in map(json.loads, resf.open())}
    todo = [r for r in runs() if (r["name"], r["variant"], r["arm"], r["rep"]) not in done]
    todo.sort(key=lambda r: r["variant"] != "null")
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, r) for r in todo]
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:  # recorded, never silently dropped
                print("ERROR", type(e).__name__, e, flush=True)
                continue
            with resf.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(r["name"], r["variant"], r["arm"], r["rep"], "claims", r["n_claimed_bonf"],
                  r["secs"], "s", flush=True)


if __name__ == "__main__":
    main()
