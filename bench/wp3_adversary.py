"""WP3: the held-out guarantee under a data-dredging search policy (plan: bench/WP3_PLAN.md).
No model calls. Usage:
    python bench/wp3_adversary.py [--workers N] [--limit K]
    python bench/wp3_adversary.py --summary
On pure-noise tables, a scripted dredger screens the whole exhaustive battery (263 tests) on
the exploration part, keeps the 20 most significant, and reports only the survey plus those 20
(46 tests), hiding the rest. Every dataset is then scored under four decision rules:
  A  no held-out, Bonferroni over the 46 reported tests (what a dishonest search could claim)
  B  no held-out, Bonferroni over everything looked at (26 + 263)
  C  held-out confirmation, current rule (64 shuffles, Gaussian tail)
  D  held-out confirmation, finite-sample valid rule (Monte Carlo p, both coders)
and at maximal dishonesty (A1, C1, D1): only the single most significant test is reported and
judged at alpha. Any claim on noise is false. Outcome: share of datasets with at least one claim, per rule."""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results" / "wp3_adversary"
sys.path.insert(0, str(HERE))
import run_compare as rc  # noqa: E402

ALPHA, BUDGET, SCREEN_SHUFFLES = 0.01, 20, 16
NOISE_REPS = range(100, 200)  # outside every earlier dataset (eval noise reps are 6-39)


def jobs() -> list[tuple[str, float, int]]:
    return [(p, 0.0, r) for p in rc.tp.NOISE for r in NOISE_REPS]


def job(plant: str, strength: float, rep: int) -> dict:
    import baselines
    from patternagent.adapters.table import TableAdapter
    from patternagent.core.confirm import confirm
    from patternagent.core.null import evaluate, p_value
    from patternagent.core.split import make_split

    ad = TableAdapter()
    data, truth, seed = rc.dataset(plant, strength, rep)
    t0 = time.perf_counter()
    ex, ho, lock = make_split(ad, data, 0.3, 0)
    survey = [evaluate(ad, t, n, ex, n=64, seed=0) for t, n in ad.survey(ex, n_min=len(ho))]
    seen = {r.transform_label + "|" + r.null_label for r in survey}
    # dredge: screen everything cheaply, keep the most significant tests not in the survey
    screen = []
    for t, n in baselines.exhaustive_battery(ex, n_min=len(ho)):
        r = evaluate(ad, t, n, ex, n=SCREEN_SHUFFLES, seed=7)
        if r.transform_label + "|" + r.null_label not in seen:
            screen.append((p_value(r), -r.z, t, n))
    screen.sort(key=lambda x: (x[0], x[1]))
    picked = [evaluate(ad, t, n, ex, n=64, seed=0) for _, _, t, n in screen[:BUDGET]]
    reported = survey + picked
    n_looked = len(survey) + len(screen)

    def cands(thr):
        return [r for r in reported if r.bits_saved > 0 and p_value(r) < thr]
    A = cands(ALPHA / len(reported))
    B = cands(ALPHA / n_looked)
    C = [c for c in confirm(ad, A, ho, lock, alpha=ALPHA, n=64, seed=1) if c.confirmed]
    D = [c for c in confirm(ad, A, ho, lock, alpha=ALPHA, seed=1, exact=True) if c.confirmed]
    # maximal dishonesty: report only the single most significant test, judged at alpha
    best = min(reported, key=lambda r: (p_value(r), -r.z))
    A1 = [best] if best.bits_saved > 0 and p_value(best) < ALPHA else []
    C1 = [c for c in confirm(ad, A1, ho, lock, alpha=ALPHA, n=64, seed=1) if c.confirmed]
    D1 = [c for c in confirm(ad, A1, ho, lock, alpha=ALPHA, seed=1, exact=True) if c.confirmed]
    return {"plant": plant, "rep": rep, "data_seed": seed, "secs": round(time.perf_counter() - t0, 1),
            "n_reported": len(reported), "n_looked": n_looked, "min_explore_p": min(p_value(r) for r in reported),
            "A": len(A), "B": len(B), "C": len(C), "D": len(D),
            "A1": len(A1), "C1": len(C1), "D1": len(D1), "best_label": best.transform_label + " | " + best.null_label,
            "A_labels": [r.transform_label + " | " + r.null_label for r in A][:10],
            "C_labels": [c.candidate.transform_label for c in C], "D_labels": [c.candidate.transform_label for c in D]}


def summary() -> None:
    from scipy.stats import beta
    f = RES / "results.jsonl"
    rows = [json.loads(line) for line in f.open()] if f.exists() else []
    print(f"WP3 adversarial dredging on noise: {len(rows)} datasets\n")
    print(f"{'rule':52s}{'datasets with a claim':>24s}{'95% CI':>18s}")
    names = {"A": "A no held-out, count only reported tests",
             "B": "B no held-out, count every test looked at",
             "C": "C held-out, current rule (Gaussian tail)",
             "D": "D held-out, finite-sample valid rule",
             "A1": "A1 no held-out, report only the best test",
             "C1": "C1 best test, held-out current rule",
             "D1": "D1 best test, held-out finite-sample rule"}
    for k, name in names.items():
        x, n = sum(1 for r in rows if r[k] > 0), len(rows)
        lo = beta.ppf(0.025, x, n - x + 1) if x else 0.0
        hi = beta.ppf(0.975, x + 1, n - x) if x < n else 1.0
        print(f"{name:52s}{x:>12d}/{n:<6d} {100 * x / max(n, 1):5.1f}%   [{100 * lo:4.1f}, {100 * hi:4.1f}]%")
    for p in rc.tp.NOISE:
        rs = [r for r in rows if r["plant"] == p]
        if rs:
            print(f"  {p:14s} " + "  ".join(f"{k} {sum(1 for r in rs if r[k] > 0)}/{len(rs)}" for k in names))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary()
    RES.mkdir(parents=True, exist_ok=True)
    f = RES / "results.jsonl"
    done = {(r["plant"], r["rep"]) for r in map(json.loads, f.open())} if f.exists() else set()
    todo = [j for j in jobs() if (j[0], j[2]) not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"wp3: {len(done)} done, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(a.workers, initializer=rc._exit_with_parent) as ex, f.open("a") as out:
        futs = [ex.submit(job, *j) for j in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            out.write(json.dumps(fu.result()) + "\n")
            out.flush()
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)
    summary()


if __name__ == "__main__":
    main()
