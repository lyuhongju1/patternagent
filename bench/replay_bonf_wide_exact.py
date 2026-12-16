"""Exact recheck for bench/replay_bonf_wide.py. Every test that the replay claimed with an
estimated p within a factor 1000 of its cutoff alpha / m is re-judged with a finite-sample
valid permutation p (as in bench/replay_bonf.py), and each dataset is scored again with the
frozen wide-v1 criteria. Tests claimed further below the cutoff keep their decision. No model
calls. Waits until the replay has all 210 runs. Usage:
    python bench/replay_bonf_wide_exact.py [--workers N]
    python bench/replay_bonf_wide_exact.py --summary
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import replay_bonf_wide as R  # noqa: E402

SRC = R.OUT / "results.jsonl"
OUT = R.OUT / "exact_recheck.jsonl"
WINDOW = 1000


def borderline(window: float = WINDOW) -> list[tuple]:
    out = []
    for r in map(json.loads, SRC.open()):
        for t in r["tests"]:
            if t.get("claimed") and t["p"] > r["threshold"] / window:
                out.append((r["plant"], r["strength"], r["rep"], t["test"], r["threshold"]))
    return out


def job(plant, strength, rep, label, thr) -> dict:
    from patternagent.adapters.table import TableAdapter
    from patternagent.core.dependence import DepSpec, evaluate_dep_exact
    from patternagent.core.spec import NullSpec, TransformSpec
    from run_wide import dataset
    from wp3_addendum import valid_p

    tag = f"{plant}_{strength}_{rep}"
    led = [json.loads(l) for l in (R.SRC / "runs" / tag / "ledger.jsonl").open()]
    scr = json.loads((R.CACHE / f"{tag}.json").read_text())["results"]
    e = None
    for x in led + scr:
        lab = x["label"] if "label" in x else x.get("transform_label", "") + " | " + x.get("null_label", "")
        if lab == label:
            e = x
            break
    data, _, _ = dataset(plant, strength, rep)
    t0 = time.perf_counter()
    if "spec" in e:
        sp = DepSpec.of(e["spec"]["kind"], e["spec"]["x"], e["spec"]["y"])
        h = evaluate_dep_exact(sp, data, n=max(500, math.ceil(1 / thr)), threshold=thr,
                               seed=R.SEED, stage="replay-exact")
        p, eff, drawn = h.p, h.excess, h.n_null
    else:
        p, eff, drawn = valid_p(TableAdapter(), TransformSpec.from_dict(e["transform"]),
                                NullSpec.from_dict(e["null"]), data,
                                n=max(500, math.ceil(2 / thr)), threshold=thr, seed=R.SEED)
    return {"plant": plant, "strength": strength, "rep": rep, "test": label, "threshold": thr,
            "p_exact": p, "effect": eff, "shuffles": drawn, "claimed_exact": bool(eff > 0 and p <= thr),
            "secs": round(time.perf_counter() - t0, 1)}


def summary() -> None:
    import wide_criteria as wc
    from run_wide import dataset
    from scipy.stats import binomtest
    ex = {(r["plant"], r["strength"], r["rep"], r["test"]): r for r in map(json.loads, OUT.open())}
    print(f"borderline tests rechecked: {len(ex)}, still claimed: "
          f"{sum(r['claimed_exact'] for r in ex.values())}")
    rows = [json.loads(l) for l in SRC.open()]
    src = {(r["plant"], r["strength"], r["rep"]): r for r in map(json.loads, (R.SRC / "results.jsonl").open())}
    tot = {"pl": [0, 0, 0, 0, 0], "no": [0, 0]}
    for r in rows:
        key = (r["plant"], r["strength"], r["rep"])
        led = {}
        tag = f"{r['plant']}_{r['strength']}_{r['rep']}"
        for x in [json.loads(l) for l in (R.SRC / "runs" / tag / "ledger.jsonl").open()] + \
                json.loads((R.CACHE / f"{tag}.json").read_text())["results"]:
            lab = x["label"] if "label" in x else x.get("transform_label", "") + " | " + x.get("null_label", "")
            led.setdefault(lab, x)
        claimed = []
        for t in r["tests"]:
            ok = t.get("claimed")
            if (*key, t["test"]) in ex:
                ok = ex[(*key, t["test"])]["claimed_exact"]
            if ok:
                x = led[t["test"]]
                claimed.append({"type": "dependence", **x["spec"]} if "spec" in x else
                               {"type": "compression", "transform": x["transform"], "null": x["null"]})
        _, truth, _ = dataset(*key)
        sc = wc.score_dataset(r["plant"], truth, claimed)
        h = src[key]
        if r["plant"].startswith("noise"):
            tot["no"][0] += bool(h["any_false"])
            tot["no"][1] += bool(sc["any_false"])
        else:
            t = tot["pl"]
            t[0] += bool(h["detected"])
            t[1] += bool(sc["detected"])
            t[2] += bool(h["detected"]) and not sc["detected"]
            t[3] += bool(sc["detected"]) and not h["detected"]
            t[4] += bool(sc["any_false"])
    t = tot["pl"]
    p = binomtest(t[2], t[2] + t[3]).pvalue if t[2] + t[3] else 1.0
    print(f"planted detected  held-out {t[0]}  correct-for-all (exact at the margin) {t[1]}   "
          f"only held-out {t[2]}, only correct-for-all {t[3]}, exact McNemar p = {p:.3g}")
    print(f"planted datasets with a false claim, correct-for-all: {t[4]}")
    print(f"noise datasets with a false claim  held-out {tot['no'][0]}  correct-for-all {tot['no'][1]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--window", type=float, default=WINDOW)
    a = ap.parse_args()
    if a.summary:
        summary()
        return
    while not SRC.exists() or sum(1 for _ in SRC.open()) < 210:
        time.sleep(60)
    done = set()
    if OUT.exists():
        done = {(r["plant"], r["strength"], r["rep"], r["test"]) for r in map(json.loads, OUT.open())}
    todo = [b for b in borderline(a.window) if b[:4] not in done]
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, *b) for b in todo]
        for f in as_completed(futs):
            r = f.result()
            with OUT.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(r["plant"], r["strength"], r["rep"], r["test"], r["claimed_exact"], r["secs"], flush=True)


if __name__ == "__main__":
    main()
