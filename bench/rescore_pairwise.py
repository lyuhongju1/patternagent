"""Post-hoc pairwise rescoring of the confirmatory runs (confirm-v1 and confirm-m2), added
after both studies, CPU only, no model calls.

The preregistered scoring credits a documented pair (a, b) when a confirmed test puts a on
one side and b on the other. A confirmed dependence test of y on two or three columns shows
that y depends on that set, not on each member. Here each such test is followed up, on the
same run's held-out rows, by a pairwise test of y on each of its m predictors at
alpha / (k m), with k the run's number of nominations. A one-predictor test keeps its credit.
Nomination j then contributes at most alpha / k to the chance of any false claim, so the
held-out bound of the proposition still holds for the pairwise claims.

Usage:  python bench/rescore_pairwise.py [--workers N]   -> bench/results/rescore_pairwise.jsonl
        python bench/rescore_pairwise.py --summary"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "results" / "rescore_pairwise.jsonl"
STUDIES = {"v1": HERE / "results" / "confirm_v1", "m2": HERE / "results" / "confirm_m2"}
ALPHA, SEED = 0.01, 0


def _rows(study):
    p = STUDIES[study] / "results.jsonl"
    return [r for r in (json.loads(x) for x in p.open()) if not r["error"]
            and r["arm"] in ("agent", "agent_hidden")]


def rescore(study: str, row: dict) -> dict:
    import confirm_data as cd
    from patternagent.adapters.table import TableAdapter
    from patternagent.core.dependence import DepSpec, evaluate_dep_exact, exact_n
    from patternagent.core.split import make_split
    from patternagent.core.spec import data_hash
    name, variant, arm, rep = row["name"], row["variant"], row["arm"], row["rep"]
    df = cd.load(name)
    data = df if variant == "real" else cd.null_copy(df, name)
    if arm == "agent_hidden":
        data = cd.hidden(data, name)
    _, heldout, _ = make_split(TableAdapter(), data, 0.3, SEED)
    lock = json.loads((STUDIES[study] / "runs" / f"{name}_{variant}_{arm}_{rep}" / "split_lock.json").read_text())
    if lock["heldout_hash"] != data_hash(heldout):
        raise RuntimeError(f"held-out rows differ from the run's lock: {name} {variant} {arm} {rep}")
    k = max(1, len(row.get("nominated") or []))
    claims, followups = [], []
    for s in row["confirmed_specs"]:
        if s.get("type") != "dependence" or s["x"] == ["__row__"]:
            continue
        xs = s["x"] if isinstance(s["x"], list) else [s["x"]]
        if len(xs) == 1:
            claims.append({"x": xs[0], "y": s["y"], "kind": s["kind"], "via": "single"})
            continue
        m = len(xs)
        thr = ALPHA / (k * m)
        for x in xs:
            h = evaluate_dep_exact(DepSpec.of(s["kind"], x, s["y"]), heldout,
                                   n=exact_n(k * m, ALPHA), threshold=thr, seed=SEED + 1)
            ok = bool(h.excess > 0 and h.p <= thr)
            followups.append({"x": x, "y": s["y"], "kind": s["kind"], "p": h.p, "thr": thr, "ok": ok})
            if ok:
                claims.append({"x": x, "y": s["y"], "kind": s["kind"], "via": f"followup of {m}"})
    return {"study": study, "name": name, "variant": variant, "arm": arm, "rep": rep, "k": k,
            "claims": claims, "followups": followups}


def summary() -> str:
    import confirm_data as cd
    from scipy.stats import binomtest
    rs = [json.loads(x) for x in OUT.open()]
    v1 = [json.loads(x) for x in (STUDIES["v1"] / "results.jsonl").open()]
    std = [r for r in v1 if r["arm"] == "standard_bonf" and r["variant"] == "real" and not r["error"]]
    from run_confirm import hits
    top10 = set()
    for r in std:
        sp = sorted(r["confirmed_specs"], key=lambda c: c["p"])[:10]
        top10 |= {(r["name"], a, b) for a, b in hits(sp, cd.known_pairs(r["name"]))}
    L = [f"rescored runs {len(rs)}"]
    for study in ("v1", "m2"):
        for arm in ("agent", "agent_hidden"):
            sel = [r for r in rs if r["study"] == study and r["arm"] == arm]
            if not sel:
                continue
            found = set()
            for n in cd.NAMES:
                kp = cd.known_pairs(n, hide=(arm == "agent_hidden"))
                orig = cd.known_pairs(n)
                runs = [r for r in sel if r["name"] == n and r["variant"] == "real"]
                for p, o in zip(kp, orig):
                    c = sum(1 for r in runs if any({cl["x"], cl["y"]} == set(p) for cl in r["claims"]))
                    if c >= 2:
                        found.add((n, *o))
            single = sum(sum(1 for p in cd.known_pairs(r["name"], hide=(arm == "agent_hidden"))
                             if any({cl["x"], cl["y"]} == set(p) for cl in r["claims"]))
                         for r in sel if r["variant"] == "real")
            nulls = [r for r in sel if r["variant"] == "null"]
            fr = sum(1 for r in nulls if r["claims"])
            ft = {r["name"] for r in nulls if r["claims"]}
            L.append(f"{study} {arm:12s} found {len(found)}/71 (2 of 3 runs); single-run {single}; "
                     f"null runs with a pairwise false claim {fr}/{len(nulls)}, tables {len(ft)}")
            if arm == "agent":
                b, c = len(found - top10), len(top10 - found)
                L.append(f"   vs ten-claim script {len(top10)}/71: agent only {b}, script only {c}, "
                         f"two-sided sign p {binomtest(b, b + c, 0.5).pvalue if b + c else 1:.2g}")
                import numpy as np
                from analyze_confirm import tango_noninferiority
                z, pz = tango_noninferiority(b, c, 71, 0.15)
                n_t = np.array([len(cd.KNOWN[t]) for t in cd.NAMES])
                A = np.array([sum(1 for x in found if x[0] == t) for t in cd.NAMES])
                S = np.array([sum(1 for x in top10 if x[0] == t) for t in cd.NAMES])
                rng = np.random.default_rng(0)
                ds = [(A[i].sum() - S[i].sum()) / n_t[i].sum()
                      for i in (rng.integers(0, len(n_t), len(n_t)) for _ in range(20000))]
                L.append(f"   Tango (margin 15) z {z:.2f} p {pz:.4f}; bootstrap over tables, "
                         f"one-sided 95% lower bound {100 * np.percentile(ds, 5):.1f} points")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        print(summary())
        return
    done = set()
    if OUT.exists():
        done = {(r["study"], r["name"], r["variant"], r["arm"], r["rep"]) for r in map(json.loads, OUT.open())}
    todo = [(s, r) for s in STUDIES for r in _rows(s)
            if (s, r["name"], r["variant"], r["arm"], r["rep"]) not in done]
    print(f"rescore: {len(done)} done, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(a.workers) as ex, OUT.open("a") as f:
        futs = [ex.submit(rescore, s, r) for s, r in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fu.result()) + "\n")
            f.flush()
            print(f"  {i}/{len(todo)}", flush=True)
    print(summary())


if __name__ == "__main__":
    main()
