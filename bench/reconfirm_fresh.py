"""Fresh-seed rerun of the held-out check in the confirmatory studies (plan:
bench/FRESH_SEED_PLAN.md). CPU only, no model calls.

In the archived runs the held-out shuffles came from a generator seeded by hashes of the test
and of the held-out rows. The proposition assumes shuffles drawn independently of the data.
Here every frozen nomination of every checked run (confirm-v1 and confirm-m2, arms agent and
agent_hidden, real tables and shuffled controls) is retested on the same held-out rows, at the
same threshold alpha / k, with the same number of shuffles, but with shuffles from a generator
seeded by one master seed drawn from the operating system once, after the nominations were
frozen and this script was committed. The master seed is saved with the output. Drawing stops
once the decision cannot change, as in the check itself. A test that stops early (flag
"stopped") carries a lower bound on p above its threshold, not a p-value; a test that is
confirmed always draws all its planned shuffles.
Multi-predictor dependence tests confirmed here are followed by the pairwise retest of
bench/rescore_pairwise.py (each predictor alone at alpha / (k m)), with fresh shuffles too.

Usage:  python bench/reconfirm_fresh.py --check N      reproduce N archived runs with the old
                                                       generator (must match to the last digit)
        python bench/reconfirm_fresh.py [--workers N]  -> bench/results/reconfirm_fresh.jsonl
        python bench/reconfirm_fresh.py --summary"""
from __future__ import annotations

import argparse
import json
import secrets
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "results" / "reconfirm_fresh.jsonl"
SEED_FILE = HERE / "results" / "reconfirm_fresh_seed.json"
STUDIES = {"v1": HERE / "results" / "confirm_v1", "m2": HERE / "results" / "confirm_m2"}
ALPHA, SPLIT_SEED = 0.01, 0
ARMS = ("agent", "agent_hidden")


def _rows(study):
    p = STUDIES[study] / "results.jsonl"
    return [r for r in (json.loads(x) for x in p.open()) if not r["error"] and r["arm"] in ARMS]


def _key(study, r):
    return f"{study}|{r['name']}|{r['variant']}|{r['arm']}|{r['rep']}"


class _Fresh:
    """Replaces the hash-seeded generators of core.null and core.dependence. Each call hands
    out the next child of the run's seed sequence, which depends on the master seed and the
    run key only, never on the data."""

    def __init__(self, master: int, key: str):
        self.seq = np.random.SeedSequence([master, *key.encode()])
        self.n = 0

    def __call__(self, *_a, **_k):
        self.n += 1
        return np.random.default_rng(self.seq.spawn(1)[0])


def rerun(study: str, row: dict, master: int | None) -> dict:
    """master=None reproduces the archived run with its own generator and early stopping."""
    import confirm_data as cd
    from patternagent.adapters.table import TableAdapter
    from patternagent.core import dependence as dep, null as nul
    from patternagent.core.dependence import DepSpec, evaluate_dep_exact, exact_n
    from patternagent.core.null import evaluate_exact
    from patternagent.core.score import coders_for
    from patternagent.core.spec import NullSpec, TransformSpec, data_hash
    from patternagent.core.split import make_split

    name, variant, arm, rep = row["name"], row["variant"], row["arm"], row["rep"]
    rd = STUDIES[study] / "runs" / f"{name}_{variant}_{arm}_{rep}"
    df = cd.load(name)
    data = df if variant == "real" else cd.null_copy(df, name)
    if arm == "agent_hidden":
        data = cd.hidden(data, name)
    adapter = TableAdapter()
    _, heldout, _ = make_split(adapter, data, 0.3, SPLIT_SEED)
    lock = json.loads((rd / "split_lock.json").read_text())
    if lock["heldout_hash"] != data_hash(heldout):
        raise RuntimeError(f"held-out rows differ from the run's lock: {rd.name}")
    rep_ = json.loads((rd / "report.json").read_text())
    noms = rep_["nominated"]
    ledger = [json.loads(x) for x in (rd / "ledger.jsonl").open()]
    comp_conf = [x for x in ledger if x.get("stage") == "confirm" and "per_coder" in x]
    k = len(noms)
    thr = ALPHA / k if k else 0.0
    fresh = _Fresh(master, _key(study, row)) if master is not None else None
    if fresh is not None:
        nul._rng = fresh
        dep._rng = fresh
    tests, ci = [], 0
    for nm in noms:
        s = nm["spec"]
        if s["type"] == "compression":
            led = comp_conf[ci]
            ci += 1
            tspec = TransformSpec.from_dict(s["transform"])
            nspec = NullSpec.from_dict(s["null"])
            if led["null"] != nspec.to_dict():
                raise RuntimeError(f"ledger order differs from nominations: {rd.name}")
            n = next(iter(led["per_coder"].values()))["n_planned"]
            h = evaluate_exact(adapter, tspec, nspec, heldout, coders=coders_for(led["compressor"]),
                               n=n, threshold=thr, seed=SPLIT_SEED + 1,
                               compressor=led["compressor"])
            p, eff, nn = h.p_emp, h.bits_saved, h.n_null
        else:
            spec = DepSpec.of(s["kind"], s["x"], s["y"])
            n = exact_n(k, ALPHA)
            try:
                h = evaluate_dep_exact(spec, heldout, n=n, threshold=thr, seed=SPLIT_SEED + 1)
                p, eff, nn = h.p, h.excess, h.n_null
            except ValueError as e:
                if "rows without missing values" not in str(e):
                    raise
                p, eff, nn = 1.0, 0.0, 0
        tests.append({"id": nm["id"], "spec": s, "p": p, "effect": eff, "n": nn, "n_planned": n,
                      "stopped": nn < n, "thr": thr,
                      "confirmed": bool(eff > 0 and p <= thr),
                      "archived_p": nm.get("heldout_p"), "archived_confirmed": bool(nm.get("confirmed"))})
    out = {"study": study, "name": name, "variant": variant, "arm": arm, "rep": rep, "k": k,
           "tests": tests}
    if fresh is None:
        return out
    claims, followups = [], []
    for t in tests:
        s = t["spec"]
        if not t["confirmed"] or s["type"] != "dependence" or s["x"] == ["__row__"]:
            continue
        xs = s["x"] if isinstance(s["x"], list) else [s["x"]]
        if len(xs) == 1:
            claims.append({"x": xs[0], "y": s["y"], "via": "single"})
            continue
        m = len(xs)
        tm = ALPHA / (k * m)
        for x in xs:
            h = evaluate_dep_exact(DepSpec.of(s["kind"], x, s["y"]), heldout, n=exact_n(k * m, ALPHA),
                                   threshold=tm, seed=SPLIT_SEED + 1)
            ok = bool(h.excess > 0 and h.p <= tm)
            followups.append({"x": x, "y": s["y"], "kind": s["kind"], "p": h.p, "thr": tm, "ok": ok})
            if ok:
                claims.append({"x": x, "y": s["y"], "via": f"followup of {m}"})
    out["pairwise_claims"], out["followups"], out["generators"] = claims, followups, fresh.n
    return out


def check(n: int) -> None:
    rows = [(s, r) for s in STUDIES for r in _rows(s)]
    step = max(1, len(rows) // n)
    bad = 0
    for s, r in rows[::step][:n]:
        o = rerun(s, r, None)
        for t in o["tests"]:
            same = t["archived_p"] is not None and abs(t["p"] - t["archived_p"]) < 1e-12
            same = same and t["confirmed"] == t["archived_confirmed"]
            bad += not same
            if not same:
                print("MISMATCH", _key(s, r), t["id"], t["p"], t["archived_p"])
        print(_key(s, r), "tests", len(o["tests"]), flush=True)
    print("mismatches", bad)


def summary() -> str:
    import confirm_data as cd
    from analyze_confirm import found_sets, tango_noninferiority
    from run_confirm import hits
    from scipy.stats import binomtest
    rs = [json.loads(x) for x in OUT.open()]
    L = [f"reran runs {len(rs)}, tests {sum(len(r['tests']) for r in rs)}"]
    flips = [(r, t) for r in rs for t in r["tests"] if t["confirmed"] != t["archived_confirmed"]]
    L.append(f"decisions changed {len(flips)} (archived confirmed -> not "
             f"{sum(1 for _, t in flips if t['archived_confirmed'])}, not -> confirmed "
             f"{sum(1 for _, t in flips if not t['archived_confirmed'])})")
    for r, t in flips:
        L.append(f"   {r['study']} {r['name']} {r['variant']} {r['arm']} {r['rep']} {t['id']} "
                 f"p {t['p']:.4g} (archived {t['archived_p']:.4g}) thr {t['thr']:.4g}")
    v1 = [json.loads(x) for x in (STUDIES["v1"] / "results.jsonl").open()]
    std = [r for r in v1 if r["arm"] == "standard_bonf" and not r["error"]]
    fs_std = found_sets(std)
    top10 = fs_std["standard_top10"]
    for study in STUDIES:
        for arm in ARMS:
            sel = [r for r in rs if r["study"] == study and r["arm"] == arm]
            if not sel:
                continue
            rows = []
            for r in sel:
                specs = [t["spec"] for t in r["tests"] if t["confirmed"]]
                rows.append({"name": r["name"], "variant": r["variant"], "arm": arm, "error": None,
                             "n_confirmed": len(specs),
                             "rediscovered": hits(specs, cd.known_pairs(r["name"], "known",
                                                                        arm == "agent_hidden"))
                             if r["variant"] == "real" else []})
            found = found_sets(rows)[arm]
            nulls = [r for r in rows if r["variant"] == "null"]
            fr = sum(1 for r in nulls if r["n_confirmed"])
            ft = {r["name"] for r in nulls if r["n_confirmed"]}
            L.append(f"{study} {arm:12s} found {len(found)}/71; null runs with a claim {fr}/{len(nulls)}, "
                     f"tables {len(ft)}")
            if arm == "agent":
                b, c = len(found - top10), len(top10 - found)
                z, pz = tango_noninferiority(b, c, 71, 0.15)
                L.append(f"   vs ten-claim script {len(top10)}/71: agent only {b}, script only {c}; "
                         f"Tango z {z:.2f} p {pz:.4f}; sign p {binomtest(b, b + c, 0.5).pvalue:.3f}")
            pw = set()
            for n in cd.NAMES:
                kp = cd.known_pairs(n, hide=(arm == "agent_hidden"))
                orig = cd.known_pairs(n)
                runs = [r for r in sel if r["name"] == n and r["variant"] == "real"]
                for p, o in zip(kp, orig):
                    if sum(1 for r in runs if any({cl["x"], cl["y"]} == set(p)
                                                 for cl in r["pairwise_claims"])) >= 2:
                        pw.add((n, *o))
            pn = sum(1 for r in sel if r["variant"] == "null" and r["pairwise_claims"])
            line = f"   pairwise rescoring found {len(pw)}/71; null runs with a pairwise claim {pn}"
            if arm == "agent":
                b, c = len(pw - top10), len(top10 - pw)
                z, pz = tango_noninferiority(b, c, 71, 0.15)
                line += f"; vs script only {b}/{c}, Tango p {pz:.4f}"
            L.append(line)
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--check", type=int, default=0)
    a = ap.parse_args()
    if a.summary:
        print(summary())
        return
    if a.check:
        check(a.check)
        return
    if SEED_FILE.exists():
        master = json.loads(SEED_FILE.read_text())["master_seed"]
    else:
        master = secrets.randbits(128)
        SEED_FILE.write_text(json.dumps({"master_seed": master, "source": "secrets.randbits(128)"}))
    done = set()
    if OUT.exists():
        done = {f"{r['study']}|{r['name']}|{r['variant']}|{r['arm']}|{r['rep']}" for r in map(json.loads, OUT.open())}
    todo = [(s, r) for s in STUDIES for r in _rows(s) if _key(s, r) not in done]
    print(f"reconfirm_fresh: {len(done)} done, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(a.workers) as ex, OUT.open("a") as f:
        futs = [ex.submit(rerun, s, r, master) for s, r in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fu.result()) + "\n")
            f.flush()
            print(f"  {i}/{len(todo)}", flush=True)
    print(summary())


if __name__ == "__main__":
    main()
