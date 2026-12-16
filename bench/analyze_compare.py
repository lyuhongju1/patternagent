"""Analysis for the WP2 comparison, frozen with bench/COMPARE_PLAN.md. Usage:
    python bench/analyze_compare.py
Reads bench/results/{table_run2, eval_agent_r1..r3, compare_*}/results.jsonl."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
sys.path.insert(0, str(HERE))
import run_compare as rc  # noqa: E402
import table_criteria as tc  # noqa: E402
import table_plants as tp  # noqa: E402

AGENTS = ["eval_agent_r1", "eval_agent_r2", "eval_agent_r3"]
SCREENS = [f"compare_screen_{k}" for k in rc.KINDS]
KEYS = rc.eval_jobs()
PLANT_KEYS = [k for k in KEYS if k[0] in tp.PLANTS]


def mcnemar(a: dict, b: dict, field: str) -> tuple[int, int, float]:
    """Exact two-sided McNemar on plant datasets: (a only, b only, p)."""
    ao = sum(1 for k in PLANT_KEYS if a[k][field] and not b[k][field])
    bo = sum(1 for k in PLANT_KEYS if b[k][field] and not a[k][field])
    p = binomtest(ao, ao + bo, 0.5).pvalue if ao + bo else 1.0
    return ao, bo, p


def _rescore(r: dict, specs: list[dict]) -> dict:
    claims = [tc.claim_of(s["transform"], s["null"]) for s in specs]
    return {**r, **rc.score_claims(r["plant"], r["truth"], claims)}


def load(tag: str) -> dict | None:
    f = RES / tag / "results.jsonl"
    if not f.exists():
        return None
    rows = {}
    for r in map(json.loads, f.open()):
        k = (r["plant"], r["strength"], r["rep"])
        if k not in set(KEYS):
            continue
        if tag == "table_run2":
            r = _rescore(r, r["survey"]["confirmed"])
            r["n_tests"] = r["survey"]["n_tests"]
        elif tag.startswith("eval_agent"):
            r = _rescore(r, r.get("confirmed_specs") or [])
        rows[k] = r
    return rows


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def main() -> None:
    arms = {t: load(t) for t in ["table_run2", *AGENTS, "compare_exhaustive", *SCREENS]}
    print(f"datasets: {len(KEYS)} ({len(PLANT_KEYS)} plant, {len(KEYS) - len(PLANT_KEYS)} noise)\n")
    print(f"{'arm':26s}{'complete':>9s}{'detected':>9s}{'loose':>7s}{'false':>7s}{'noiseFA':>8s}"
          f"{'tests/ds':>10s}{'cpu s/ds':>9s}")
    for t, rows in arms.items():
        if rows is None:
            print(f"{t:26s}  (not run)")
            continue
        vals = list(rows.values())
        noise = [r for r in vals if r["plant"] in tp.NOISE]
        nt = statistics.median(r.get("n_tests", 0) for r in vals)
        secs = statistics.mean(r.get("secs", 0) for r in vals)
        print(f"{t:26s}{len(rows):>5d}/{len(KEYS)}{sum(r['detected'] for r in vals):>9d}"
              f"{sum(r['detected_loose'] for r in vals):>7d}{sum(r['any_false'] for r in vals):>7d}"
              f"{sum(r['any_false'] for r in noise):>8d}{nt:>10.0f}{secs:>9.1f}")
    full = {t: r for t, r in arms.items() if r is not None and len(r) == len(KEYS)}

    ex = full.get("compare_exhaustive")
    if ex:
        print("\nP1: agent vs exhaustive battery (frozen detection, 210 plant datasets)")
        for t in AGENTS:
            if t in full:
                ao, eo, p = mcnemar(full[t], ex, "detected")
                print(f"  {t}: agent only {ao}, exhaustive only {eo}, McNemar p = {p:.3g}")
        fa = sum(r["any_false"] for r in ex.values())
        r1 = full.get("eval_agent_r1")
        if r1:
            ao, eo, p = mcnemar(r1, ex, "detected")
            if eo >= ao:
                verdict = "exhaustive battery matches or beats the agent"
            elif p < 0.05 and all(mcnemar(full[t], ex, "detected")[0] > mcnemar(full[t], ex, "detected")[1]
                                  for t in AGENTS if t in full):
                verdict = "agent finds more than the exhaustive battery"
            else:
                verdict = "no significant difference"
            print(f"  exhaustive false-claim datasets: {fa}/{len(KEYS)}")
            print(f"  preregistered reading: {verdict}")
        ag_tests = [r["n_tests"] for t in AGENTS if t in full for r in full[t].values()]
        print(f"\nS1: tests per dataset: agent median {statistics.median(ag_tests):.0f}, "
              f"max {max(ag_tests)}; survey {statistics.median(r['n_tests'] for r in full['table_run2'].values()):.0f}; "
              f"exhaustive {statistics.median(r['n_tests'] for r in ex.values()):.0f}")

    r1 = full.get("eval_agent_r1")
    done = [s for s in SCREENS if s in full]
    if r1 and done:
        print("\nS2: agent r1 vs standard screens (loose detection, Holm over the screens run)")
        res = [(s, *mcnemar(r1, full[s], "detected_loose")) for s in done]
        for (s, ao, so, p), ph in zip(res, holm([x[3] for x in res])):
            print(f"  {s}: agent only {ao}, screen only {so}, p = {p:.3g}, Holm p = {ph:.3g}")

    print("\nS3: detected per plant and strength (frozen / loose)")
    cols = [t for t in full]
    print(f"{'plant':9s}{'str':>5s}" + "".join(f"{t.replace('compare_', '').replace('eval_', '')[:12]:>13s}" for t in cols))
    for p in tp.PLANTS:
        for s in tp.STRENGTHS[p]:
            ks = [k for k in PLANT_KEYS if k[0] == p and k[1] == s]
            cells = []
            for t in cols:
                d = sum(full[t][k]["detected"] for k in ks)
                lo = sum(full[t][k]["detected_loose"] for k in ks)
                fl = "*" if any(full[t][k]["any_false"] for k in ks) else " "
                cells.append(f"{d}/{lo}{fl}")
            print(f"{p:9s}{s:5.2f}" + "".join(f"{c:>13s}" for c in cells))
    print("(frozen detected / loose detected of 7; * = a false claim in the cell)")


if __name__ == "__main__":
    main()
