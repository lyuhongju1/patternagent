"""Analysis of the step-7 evaluation, as preregistered in EVAL_PLAN.md. Usage:
    python bench/analyze_eval.py            (prints tables; missing arms are skipped)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import table_criteria as tc  # noqa: E402
import table_plants as tp  # noqa: E402
from patternagent.agent.baseline import claim_to_test  # noqa: E402
from run_agent_bench import model_claims  # noqa: E402

RES = HERE / "results"
PLANT_REPS = range(3, 10)
NOISE_REPS = range(6, 40)
ARMS = ["eval_agent_r1", "eval_agent_r2", "eval_agent_r3", "eval_placebo_r1", "eval_backbone_r1"]


def keys():
    ks = [(p, 0.0, r) for p in tp.NOISE for r in NOISE_REPS]
    ks += [(p, s, r) for p in tp.PLANTS for s in tp.STRENGTHS[p] for r in PLANT_REPS]
    return ks


def load(tag: str) -> dict | None:
    f = RES / tag / "results.jsonl"
    if not f.exists():
        return None
    out = {}
    for r in map(json.loads, f.open()):
        k = (r["plant"], r["strength"], r["rep"])
        if tag == "table_run2":
            conf = r["survey"]["confirmed"]
        elif r.get("arm") == "backbone":  # the model's structured claims (see EVAL_PLAN change 1)
            rd = RES / tag / "runs" / f"{r['plant']}_{r['strength']}_{r['rep']}"
            conf = [claim_to_test("table", c) for c in model_claims(r, rd)]
        else:  # agent or placebo: the confirmed (transform, null) specs
            conf = r.get("confirmed_specs", [])
        sc = tc.score_dataset(r["plant"], r["truth"], conf) if not r.get("error") else \
            {"detected": False, "any_false": False, "false_claims": []}
        out[k] = {**sc, "error": r.get("error"), "cost": r.get("cost_usd", 0.0)}
    return out


def mcnemar(gain: int, loss: int) -> float:
    n = gain + loss
    return 1.0 if n == 0 else binomtest(gain, n, 0.5).pvalue


def main() -> None:
    ks = keys()
    plant_ks = [k for k in ks if k[0] in tp.PLANTS]
    noise_ks = [k for k in ks if k[0] in tp.NOISE]
    survey = load("table_run2")
    arms = {t: load(t) for t in ARMS}
    print(f"datasets: {len(ks)} ({len(plant_ks)} plant, {len(noise_ks)} noise)\n")
    print(f"{'arm':18s}{'complete':>10s}{'detected':>10s}{'false':>7s}{'noise FA':>10s}"
          f"{'errors':>8s}{'cost':>8s}")
    for tag, d in [("table_run2", survey)] + list(arms.items()):
        if d is None:
            print(f"{tag:18s}  (not run)")
            continue
        have = [k for k in ks if k in d]
        print(f"{tag:18s}{len(have):>6d}/{len(ks):<3d}"
              f"{sum(d[k]['detected'] for k in have if k in plant_ks):>10d}"
              f"{sum(d[k]['any_false'] for k in have):>7d}"
              f"{sum(d[k]['any_false'] for k in have if k in noise_ks):>10d}"
              f"{sum(1 for k in have if d[k]['error']):>8d}"
              f"{sum(d[k]['cost'] for k in have):>8.2f}")

    print("\nOutcome 1: gain over the survey (plant datasets)")
    wins = []
    for tag in ARMS[:4]:
        d = arms[tag]
        if d is None or any(k not in d for k in ks):
            print(f"  {tag}: incomplete")
            continue
        g = sum(d[k]["detected"] and not survey[k]["detected"] for k in plant_ks)
        l_ = sum(survey[k]["detected"] and not d[k]["detected"] for k in plant_ks)
        f = sum(d[k]["any_false"] for k in ks)
        print(f"  {tag}: gain {g}, loss {l_}, McNemar p = {mcnemar(g, l_):.3g}, "
              f"false-claim datasets {f}/{len(ks)}")
        if tag.startswith("eval_agent"):
            wins.append((g > l_, mcnemar(g, l_), f <= 3))
    if len(wins) == 3:
        ok = all(w[0] for w in wins) and wins[0][1] < 0.05 and all(w[2] for w in wins)
        print(f"  preregistered verdict: agent finds more at the same false-claim rate: {ok}")

    a, pl = arms["eval_agent_r1"], arms["eval_placebo_r1"]
    if a and pl and all(k in a and k in pl for k in ks):
        g = sum(a[k]["detected"] and not pl[k]["detected"] for k in plant_ks)
        l_ = sum(pl[k]["detected"] and not a[k]["detected"] for k in plant_ks)
        print(f"\nOutcome 3: agent r1 vs placebo: agent-only {g}, placebo-only {l_}, "
              f"McNemar p = {mcnemar(g, l_):.3g}")

    print("\nOutcome 5: detected per plant and strength")
    cols = [("survey", survey)] + [(t.replace("eval_", ""), d) for t, d in arms.items() if d]
    print(f"{'plant':9s}{'str':>6s}" + "".join(f"{c:>13s}" for c, _ in cols))
    for p in tp.PLANTS:
        for s in tp.STRENGTHS[p]:
            kk = [k for k in plant_ks if k[0] == p and k[1] == s]
            cells = []
            for _, d in cols:
                have = [k for k in kk if k in d]
                cells.append(f"{sum(d[k]['detected'] for k in have)}/{len(have)}"
                             f"{'*' if any(d[k]['any_false'] for k in have) else ''}")
            print(f"{p:9s}{s:6.2f}" + "".join(f"{c:>13s}" for c in cells))
    print("(* = at least one dataset in the cell with a false claim)")


if __name__ == "__main__":
    main()
