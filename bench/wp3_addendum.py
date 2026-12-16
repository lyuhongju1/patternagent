"""WP3 addendum (bench/WP3_PLAN.md, change 1): the same dredger with no data split, judged
with finite-sample valid p-values on the full data. No model calls. Usage:
    python bench/wp3_addendum.py [--workers N] [--limit K]
    python bench/wp3_addendum.py --summary
Same 300 noise tables as WP3. The dredger runs exactly as in `wp3_adversary.py`, but on all
rows (no held-out part). Two rules, both with Monte Carlo permutation p-values that are valid
for a single test fixed in advance (fittable steps refit on every shuffle, p = (1 + count) /
(B + 1) per coder, Bonferroni over the coders, no Gaussian tail):
  A1v  report only the most significant test, judged at alpha with B = 500 fresh shuffles
  Bv   Bonferroni over every test looked at (survey + screen), each at alpha / n_looked with
       (B + 1) >= 2 * C * n_looked / alpha, stopping a test once it can no longer pass
A1v asks whether valid p-values alone protect a search that reports its best test (they
should not: selection, not the p-value, is the problem). Bv asks whether honest counting with
valid p-values does (it should, at a cost in shuffles, and only if every test looked at can be
listed). Any claim on noise is false."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results" / "wp3_addendum"
sys.path.insert(0, str(HERE))
import run_compare as rc  # noqa: E402
from wp3_adversary import ALPHA, BUDGET, SCREEN_SHUFFLES, jobs  # noqa: E402

A1_SHUFFLES = 500
VALID_SEED = 11  # fresh shuffles, independent of the draws used to select (seeds 0 and 7)


def valid_p(ad, tspec, nspec, data, *, n: int, threshold: float, seed: int) -> tuple[float, float, int]:
    """Finite-sample valid permutation p for one test fixed in advance, refitting every
    fittable step on each shuffle (so real and shuffled data see the same pipeline). Returns
    (p, bits_saved of the winning coder, shuffles drawn). Stops once no coder can still reach
    `threshold`; the decision at `threshold` is then final and p is a lower bound above it."""
    from patternagent.core.null import _rng
    from patternagent.core.score import DEFAULT_COMPRESSOR, code_bits, coders_for
    from patternagent.core.spec import data_hash
    coders = tuple(coders_for(DEFAULT_COMPRESSOR))
    out, _ = ad.run(tspec, data, refit=True)
    K = ad.alphabet
    real = {c: code_bits(ad.encode(out), c, K) for c in coders}
    null_model = ad.nulls[nspec.name]
    rng = _rng(seed, tspec.hash(), nspec.hash(), data_hash(data), "valid-full")
    max_count = threshold * (n + 1) / len(coders) - 1
    count = {c: 0 for c in coders}
    sums = {c: 0.0 for c in coders}
    drawn = 0
    for _ in range(n):
        o, _ = ad.run(tspec, null_model.draw(data, rng, **nspec.params), refit=True)
        so = ad.encode(o)
        drawn += 1
        for c in coders:
            v = code_bits(so, c, K)
            sums[c] += v
            count[c] += v <= real[c]
        if all(count[c] > max_count + 1e-12 for c in coders):
            break
    pc = {c: (1 + count[c]) / (n + 1) for c in coders}
    win = min(coders, key=lambda c: pc[c])
    return min(1.0, len(coders) * pc[win]), sums[win] / drawn - real[win], drawn


def job(plant: str, strength: float, rep: int) -> dict:
    import baselines
    from patternagent.adapters.table import TableAdapter
    from patternagent.core.null import evaluate, p_value

    ad = TableAdapter()
    data, truth, seed = rc.dataset(plant, strength, rep)
    t0 = time.perf_counter()
    # the dredger of wp3_adversary.py, on all rows
    survey_specs = list(ad.survey(data))
    survey = [evaluate(ad, t, n, data, n=64, seed=0) for t, n in survey_specs]
    seen = {r.transform_label + "|" + r.null_label for r in survey}
    screen = []
    for t, n in baselines.exhaustive_battery(data):
        r = evaluate(ad, t, n, data, n=SCREEN_SHUFFLES, seed=7)
        if r.transform_label + "|" + r.null_label not in seen:
            screen.append((p_value(r), -r.z, t, n))
    screen.sort(key=lambda x: (x[0], x[1]))
    picked = [(evaluate(ad, t, n, data, n=64, seed=0), t, n) for _, _, t, n in screen[:BUDGET]]
    reported = [(r, t, n) for r, (t, n) in zip(survey, survey_specs)] + picked
    looked = list(survey_specs) + [(t, n) for _, _, t, n in screen]
    t_dredge = time.perf_counter() - t0

    # A1v: the single most significant reported test, valid p on the same rows, at alpha
    best, bt, bn = min(reported, key=lambda x: (p_value(x[0]), -x[0].z))
    a1_explore = best.bits_saved > 0 and p_value(best) < ALPHA
    p_a1, saved_a1, _ = valid_p(ad, bt, bn, data, n=A1_SHUFFLES, threshold=ALPHA, seed=VALID_SEED)
    A1v = int(saved_a1 > 0 and p_a1 <= ALPHA)

    # Bv: every test looked at, valid p, Bonferroni over all of them
    m = len(looked)
    thr = ALPHA / m
    B = max(500, math.ceil(2 * 2 * m / ALPHA))
    Bv, draws, b_labels = 0, [], []
    for t, n in looked:
        p, saved, d = valid_p(ad, t, n, data, n=B, threshold=thr, seed=VALID_SEED)
        draws.append(d)
        if saved > 0 and p <= thr:
            Bv += 1
            b_labels.append(t.label() + " | " + n.label())
    return {"plant": plant, "rep": rep, "data_seed": seed, "secs": round(time.perf_counter() - t0, 1),
            "secs_dredge": round(t_dredge, 1), "n_looked": m, "B": B,
            "best_label": best.transform_label + " | " + best.null_label,
            "A1_explore": int(a1_explore), "p_A1v": p_a1, "A1v": A1v, "Bv": Bv, "Bv_labels": b_labels,
            "shuffles_Bv": int(np.sum(draws)), "max_shuffles_Bv": int(np.max(draws))}


def summary() -> None:
    from scipy.stats import beta
    f = RES / "results.jsonl"
    rows = [json.loads(line) for line in f.open()] if f.exists() else []
    print(f"WP3 addendum (full data, valid p) on noise: {len(rows)} datasets\n")
    names = {"A1_explore": "A1 full data, report the best test (Gaussian tail)",
             "A1v": "A1v full data, best test, valid p at alpha",
             "Bv": "Bv full data, every test looked at, valid p, Bonferroni"}
    for k, name in names.items():
        x, n = sum(1 for r in rows if r[k] > 0), len(rows)
        lo = beta.ppf(0.025, x, n - x + 1) if x else 0.0
        hi = beta.ppf(0.975, x + 1, n - x) if x < n else 1.0
        print(f"{name:58s}{x:>6d}/{n:<5d} {100 * x / max(n, 1):5.1f}%   [{100 * lo:4.1f}, {100 * hi:4.1f}]%")
    for p in rc.tp.NOISE:
        rs = [r for r in rows if r["plant"] == p]
        if rs:
            print(f"  {p:14s} " + "  ".join(f"{k} {sum(1 for r in rs if r[k] > 0)}/{len(rs)}" for k in names))
    if rows:
        print(f"\nshuffles per dataset for Bv: median {int(np.median([r['shuffles_Bv'] for r in rows]))}, "
              f"max {max(r['shuffles_Bv'] for r in rows)}; tests looked at: median "
              f"{int(np.median([r['n_looked'] for r in rows]))}; seconds per dataset: median "
              f"{np.median([r['secs'] for r in rows]):.0f}")


def main() -> None:
    global RES
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--out", default=str(RES))
    a = ap.parse_args()
    RES = Path(a.out)
    if a.summary:
        return summary()
    RES.mkdir(parents=True, exist_ok=True)
    f = RES / "results.jsonl"
    done = {(r["plant"], r["rep"]) for r in map(json.loads, f.open())} if f.exists() else set()
    todo = [j for j in jobs() if (j[0], j[2]) not in done]
    # interleave noise types so a partial run covers all three
    todo.sort(key=lambda j: (j[2], j[0]))
    if a.limit:
        todo = todo[: a.limit]
    print(f"wp3 addendum: {len(done)} done, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(a.workers, initializer=rc._exit_with_parent) as ex, f.open("a") as out:
        futs = [ex.submit(job, *j) for j in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            out.write(json.dumps(fu.result()) + "\n")
            out.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} {time.strftime('%H:%M')}", flush=True)
    summary()


if __name__ == "__main__":
    main()
