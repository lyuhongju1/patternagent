"""Choose the single script comparator for the confirmatory study on the six pilot tables of
real-v1 (bench/real_data.py), before any confirmatory run. Usage:
    python bench/pick_comparator.py            # runs what is missing, then prints the table
    python bench/pick_comparator.py --summary
Candidates: fixed_triangle (read from real-v1 results), fixed, fixed_screen and screen_bonf
(wide.run_fixed_all, held-out confirmation, cached screen) and standard_bonf (every pair on
the full table, Bonferroni; bench/standard_script.py). Rule, stated before the result: the
candidate rediscovering the most of the 26 known findings wins; ties go to fewer claims on
null controls, then to the simpler script (standard_bonf, screen_bonf, fixed, fixed_triangle)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import real_data as rd  # noqa: E402
from standard_script import standard_bonf  # noqa: E402

OUT = HERE / "results" / "confirm_pick" / "results.jsonl"
CACHE = HERE / "results" / "real_screen_cache"
ORDER = ["standard_bonf", "screen_bonf", "fixed", "fixed_screen", "fixed_triangle"]


def run(name: str, variant: str) -> list[dict]:
    from patternagent.adapters.table import TableAdapter
    from patternagent.agent import wide
    df = rd.load(name)
    data = df if variant == "real" else rd.null_copy(df, name)
    rows = []
    t0 = time.perf_counter()
    s = standard_bonf(data)
    rows.append(("standard_bonf", s["confirmed_specs"], time.perf_counter() - t0))
    t0 = time.perf_counter()
    outs = wide.run_fixed_all(TableAdapter(), data, wide.WideConfig(), CACHE / f"{name}_{variant}.json")
    for arm in ("fixed", "fixed_screen", "screen_bonf"):
        rows.append((arm, [c["spec"] for c in outs[arm]["confirmed"]], time.perf_counter() - t0))
    return [{"name": name, "variant": variant, "arm": arm, "n_confirmed": len(sp),
             "rediscovered": rd.rediscovered(name, sp) if variant == "real" else [],
             "secs": round(sec, 1)} for arm, sp, sec in rows]


def summary(rows: list[dict]) -> str:
    v1 = [json.loads(x) for x in (HERE / "results" / "real_v1" / "results.jsonl").open()]
    rows = rows + [{k: r[k] for k in ("name", "variant", "arm", "n_confirmed", "rediscovered")}
                   for r in v1 if r["arm"] == "fixed_triangle" and not r["error"]]
    L, score = [], {}
    for arm in ORDER:
        rs = [r for r in rows if r["arm"] == arm]
        found = sum(len(r["rediscovered"]) for r in rs if r["variant"] == "real")
        claims = sum(r["n_confirmed"] for r in rs if r["variant"] == "real")
        null = sum(r["n_confirmed"] for r in rs if r["variant"] == "null")
        n = len({r["name"] for r in rs})
        score[arm] = (found, -null, -ORDER.index(arm))
        L.append(f"{arm:15s} tables {n}  known rediscovered {found}/26  claims on real {claims}  "
                 f"claims on nulls {null}")
    done = all(len({r["name"] for r in rows if r["arm"] == a}) == 6 for a in ORDER)
    if done:
        L.append(f"chosen by the stated rule: {max(score, key=score.get)}")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in OUT.open()] if OUT.exists() else []
    if not a.summary:
        done = {(r["name"], r["variant"]) for r in rows}
        with OUT.open("a") as f:
            for name in rd.NAMES:
                for v in ("real", "null"):
                    if (name, v) in done:
                        continue
                    for r in run(name, v):
                        rows.append(r)
                        f.write(json.dumps(r) + "\n")
                        f.flush()
                    print(f"{time.strftime('%H:%M')} {name} {v} done", flush=True)
    print(summary(rows))


if __name__ == "__main__":
    main()
