"""Analysis of the wide-table evaluation (bench/WIDE_PLAN.md). Usage:
    python bench/analyze_wide.py [--agent TAG] [--prefix wide_]
Reads bench/results/<prefix><arm>/results.jsonl for each arm present."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import beta, binomtest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wide_plants as wp  # noqa: E402

FIXED = ["fixed", "fixed_triangle", "fixed_screen", "screen_bonf", "survey"]


def load(tag):
    p = HERE / "results" / tag / "results.jsonl"
    if not p.exists():
        return None
    rows = {}
    for r in map(json.loads, p.open()):
        rows[(r["plant"], r["strength"], r["rep"])] = r
    return rows


def cp(k, n):
    lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return lo, hi


def mcnemar(a, b, keys, field="detected"):
    ga = sum(1 for k in keys if a[k][field] and not b[k][field])
    gb = sum(1 for k in keys if b[k][field] and not a[k][field])
    p = binomtest(ga, ga + gb, 0.5).pvalue if ga + gb else 1.0
    return ga, gb, p


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="wide_agent")
    ap.add_argument("--prefix", default="wide_")
    a = ap.parse_args()
    arms = {"agent": load(a.agent), **{f: load(a.prefix + f) for f in FIXED}}
    arms = {k: v for k, v in arms.items() if v}
    if "fixed" in arms:  # the fixed run also holds fixed_screen and screen_bonf
        for alt in ("fixed_triangle", "fixed_screen", "screen_bonf"):
            if alt not in arms and all("alt" in r for r in arms["fixed"].values()):
                arms[alt] = {k: {**r["alt"][alt], "error": r["error"], "cost_usd": 0.0}
                             for k, r in arms["fixed"].items()}
        arms = {k: arms[k] for k in ["agent", *FIXED] if k in arms}
    keys = sorted(set.intersection(*(set(v) for v in arms.values())))
    plant_keys = [k for k in keys if k[0] in wp.PLANTS]
    print(f"datasets in every arm: {len(keys)} ({len(plant_keys)} plant)\n")

    print(f"{'arm':14s} {'detected':>9s} {'loose':>6s} {'joint':>6s}  false-claim datasets (95% CI)   errors  cost")
    for name, rows in arms.items():
        d = sum(rows[k]["detected"] for k in plant_keys)
        lo = sum(rows[k]["detected_loose"] for k in plant_keys)
        jt = sum(rows[k]["detected"] for k in plant_keys if k[0] in ("groups", "xor"))
        f = sum(rows[k]["any_false"] for k in keys)
        ci = cp(f, len(keys))
        err = sum(1 for k in keys if rows[k]["error"])
        c = sum(rows[k].get("cost_usd", 0) for k in keys)
        print(f"{name:14s} {d:9d} {lo:6d} {jt:6d}  {f:3d}/{len(keys)} [{100*ci[0]:.1f}, {100*ci[1]:.1f}]%"
              f"   {err:6d}  ${c:.2f}")

    if "agent" in arms and "fixed_triangle" in arms:
        ga, gb, p = mcnemar(arms["agent"], arms["fixed_triangle"], plant_keys)
        print(f"\nP1 agent vs fixed_triangle (frozen detection): agent-only {ga}, "
              f"fixed_triangle-only {gb}, exact McNemar p = {p:.3g}")
        if ga > gb and p < 0.05:
            verdict = "agent finds more: model judgment adds detections beyond the best scripted rule"
        elif gb >= ga:
            verdict = "fixed_triangle finds at least as many: the agent's gains are reproduced by a script"
        else:
            verdict = "no significant difference"
        print(f"  preregistered reading: {verdict}")
        sec = [f for f in ("fixed", "fixed_screen", "screen_bonf", "survey") if f in arms]
        res = [mcnemar(arms["agent"], arms[f], plant_keys) for f in sec]
        for f, (x, y, p), ph in zip(sec, res, holm([r[2] for r in res])):
            print(f"  agent vs {f:14s}: {x} vs {y}, p = {p:.3g}, Holm {ph:.3g}")
        ga, gb, p = mcnemar(arms["agent"], arms["fixed_triangle"], plant_keys, "detected_loose")
        print(f"  agent vs fixed_triangle, loose detection: {ga} vs {gb}, p = {p:.3g}")

    print("\nPer plant and strength (frozen detected / n), arms in order:", ", ".join(arms))
    cells = defaultdict(list)
    for k in plant_keys:
        cells[(k[0], k[1])].append(k)
    for (pl, s), ks in sorted(cells.items()):
        print(f"  {pl:8s} {s:5}: " + "  ".join(
            f"{sum(arms[n][k]['detected'] for k in ks)}/{len(ks)}" for n in arms))
    if "agent" in arms:
        ag = arms["agent"]
        nf = sorted(ag[k].get("n_focused", 0) for k in keys)
        orig = defaultdict(int)
        for k in keys:
            for o in ag[k].get("nominated_origin", []):
                orig[o] += 1
        print(f"\nagent focused tests: median {nf[len(nf)//2]}, max {nf[-1]}; nominations by "
              f"origin {dict(orig)}")
        for k in keys:
            if ag[k]["any_false"]:
                print(f"  agent false claim: {k} {ag[k]['false_claims']} {ag[k].get('confirmed_tests')}")


if __name__ == "__main__":
    main()
