"""Analysis of the second-model replication (bench/CONFIRM_M2_PLAN.md). The primary
statistics are those of confirm-v1 (analyze_confirm.primaries, unchanged), computed on the
second model's agent and agent_unchecked runs, with the standard script's runs taken from
confirm-v1 (the script uses no model)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from scipy.stats import beta, binomtest, fisher_exact

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_confirm as ac  # noqa: E402
import confirm_data as cd  # noqa: E402

V1 = HERE / "results" / "confirm_v1" / "results.jsonl"


def _v1() -> list[dict]:
    return [r for r in (json.loads(x) for x in V1.open()) if not r["error"]]


def report(rows: list[dict]) -> str:
    ok = [r for r in rows if not r["error"]]
    v1 = _v1()
    std = [r for r in v1 if r["arm"] == "standard_bonf"]
    tables = {r["name"] for r in ok if r["arm"] == "agent" and r["variant"] == "real"}
    tables = {n for n in tables
              if sum(1 for r in ok if r["name"] == n and r["arm"] == "agent" and r["variant"] == "real") == 3}
    fs = ac.found_sets(ok + std)
    total = sum(len(cd.KNOWN[n]) for n in tables)
    L = [f"tables complete {len(tables)} of {len(cd.NAMES)}, known relationships {total}"]
    L += ["replication primaries (Holm over R1, R2):"] + ["  " + x for x in ac.primaries(ok + std, fs, tables)]
    # table-level safety (added for both studies after confirm-v1, runs on a table share data and split)
    null = lambda arm: [r for r in ok if r["arm"] == arm and r["variant"] == "null"]
    ta = {r["name"] for r in null("agent") if r["n_confirmed"] > 0}
    tu = {r["name"] for r in null("agent_unchecked") if r["n_confirmed"] > 0}
    na, nu = len({r["name"] for r in null("agent")}), len({r["name"] for r in null("agent_unchecked")})
    p = fisher_exact([[len(tu), nu - len(tu)], [len(ta), na - len(ta)]], alternative="greater")[1] if na and nu else 1
    hi = beta.ppf(0.975, len(ta) + 1, na - len(ta)) if len(ta) < na else 1.0
    L.append(f"table level: tables with a false claim, agent {len(ta)}/{na} (upper 95% {100*hi:.0f}%) "
             f"vs unchecked {len(tu)}/{nu}; Fisher one-sided p {p:.2e}")
    L.append("null controls (every claim false):")
    for arm in ("agent", "agent_unchecked"):
        rs = null(arm)
        x = sum(1 for r in rs if r["n_confirmed"] > 0)
        L.append(f"  {arm:15s} runs with a false claim {x}/{len(rs)}, false claims {sum(r['n_confirmed'] for r in rs)}")
    real = [r for r in ok if r["variant"] == "real" and r["arm"] == "agent" and r["name"] in tables]
    single = sum(len(r["rediscovered"]) for r in real)
    L.append(f"single-run recall: {single} in {3 * total} chances; claims on real tables per run-set "
             f"{sum(r['n_confirmed'] for r in real) / 3:.0f}")
    fs1 = ac.found_sets(v1)
    m2, s1 = {t for t in fs["agent"] if t[0] in tables}, {t for t in fs1["agent"] if t[0] in tables}
    b, c = len(m2 - s1), len(s1 - m2)
    ps = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    L.append(f"second model vs confirm-v1 agent (descriptive): {len(m2)} vs {len(s1)} of {total}; "
             f"second only {b}, first only {c}, two-sided sign p {ps:.3f}")
    L.append(f"  {ac.paired(fs, 'agent', 'standard_bonf', tables)}")
    L.append(f"errors {sum(1 for r in rows if r['error'])}  cost ${sum(r['cost_usd'] for r in rows):.2f}")
    return "\n".join(L)


if __name__ == "__main__":
    f = HERE / "results" / (sys.argv[1] if len(sys.argv) > 1 else "confirm_m2") / "results.jsonl"
    print(report([json.loads(x) for x in f.open()]))
