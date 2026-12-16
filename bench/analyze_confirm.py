"""Analysis for the confirmatory study (bench/CONFIRM_PLAN.md). report(rows) prints every
preregistered outcome. A known relationship counts as found by an agent arm when at least 2
of its 3 runs rediscover it; standard_top10 is standard_bonf cut to its 10 smallest p-values
per table, the same claim budget as the agent."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest, fisher_exact, norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confirm_data as cd  # noqa: E402

AGENTS = ("agent", "agent_hidden")


def found_sets(rows: list[dict]) -> dict:
    """arm -> set of (table, a, b) found on the real tables. Hidden-arm hits are mapped back
    to original names by position in KNOWN."""
    from run_confirm import hits
    out = {}
    real = [r for r in rows if r["variant"] == "real" and not r["error"]]
    for arm in AGENTS:
        s = set()
        for n in cd.NAMES:
            rs = [r for r in real if r["arm"] == arm and r["name"] == n]
            if not rs:
                continue
            kp = cd.known_pairs(n, "known", hide=(arm == "agent_hidden"))
            orig = cd.known_pairs(n)
            for p, o in zip(kp, orig):
                if sum(1 for r in rs if tuple(p) in {tuple(h) for h in r["rediscovered"]}) >= 2:
                    s.add((n, *o))
        out[arm] = s
    for arm, cut in (("standard_bonf", None), ("standard_top10", 10)):
        s = set()
        for r in real:
            if r["arm"] != "standard_bonf":
                continue
            sp = sorted(r["confirmed_specs"], key=lambda c: c["p"])[:cut] if cut else r["confirmed_specs"]
            s |= {(r["name"], a, b) for a, b in hits(sp, cd.known_pairs(r["name"]))}
        out[arm] = s
    return out


def paired(fs: dict, a: str, b: str, tables: set) -> str:
    universe = {(n, x, y) for n in tables for x, y in cd.known_pairs(n)}
    A, B = fs[a] & universe, fs[b] & universe
    only_a, only_b = len(A - B), len(B - A)
    both, neither = len(A & B), len(universe) - len(A | B)
    d = only_a + only_b
    p_gt = binomtest(only_a, d, 0.5, alternative="greater").pvalue if d else 1.0
    p_lt = binomtest(only_a, d, 0.5, alternative="less").pvalue if d else 1.0
    return (f"{a} vs {b}: {a} only {only_a}, {b} only {only_b}, both {both}, neither {neither} "
            f"of {len(universe)}; one-sided sign p ({a} better) {p_gt:.4f}, ({b} better) {p_lt:.4f}")


def tango_noninferiority(b: int, c: int, n: int, margin: float) -> tuple[float, float]:
    """Tango (1998) score test of H0: p_a - p_b <= -margin for paired binary outcomes;
    b = found by a only, c = found by b only, n pairs. The variance of (b - c) / n is taken
    at the maximum-likelihood cell probabilities restricted to p10 - p01 = -margin.
    Returns (z, one-sided p)."""
    from scipy.optimize import brentq
    a = n - b - c
    d = margin
    score = lambda q: (b / (q - d) if b else 0.0) + c / q - (2 * a / (1 - 2 * q + d) if a else 0.0)
    lo, hi = d + 1e-12, (1 + d) / 2 - 1e-12
    if b == 0 and score(lo) <= 0:  # maximum on the boundary p10 = 0
        q = d
    elif score(hi) >= 0:  # maximum on the boundary p00 = 0
        q = (1 + d) / 2
    else:
        q = brentq(score, lo, hi)
    var = ((q - d) + q - d * d) / n
    z = ((b - c) / n + d) / np.sqrt(max(var, 1e-12))
    return float(z), float(norm.sf(z))


def primaries(ok: list[dict], fs: dict, tables: set) -> list[str]:
    null = lambda arm: [r for r in ok if r["arm"] == arm and r["variant"] == "null"]
    a, u = null("agent"), null("agent_unchecked")
    xa, xu = sum(r["n_confirmed"] > 0 for r in a), sum(r["n_confirmed"] > 0 for r in u)
    p1 = fisher_exact([[xu, len(u) - xu], [xa, len(a) - xa]], alternative="greater")[1] if a and u else 1.0
    universe = {(n, x, y) for n in tables for x, y in cd.known_pairs(n)}
    A, B = fs["agent"] & universe, fs["standard_top10"] & universe
    z, p2 = tango_noninferiority(len(A - B), len(B - A), len(universe), 0.15) if universe else (0, 1.0)
    ps = sorted([("safety", p1), ("non-inferiority", p2)], key=lambda t: t[1])
    holm = {ps[0][0]: ps[0][1] < 0.025}
    holm[ps[1][0]] = holm[ps[0][0]] and ps[1][1] < 0.05
    return [f"P1 safety: runs with a false claim on nulls, unchecked {xu}/{len(u)} vs agent {xa}/{len(a)}; "
            f"Fisher one-sided p {p1:.2e}; rejected under Holm: {holm['safety']}",
            f"P2 non-inferiority (margin 15 points): agent {len(A)}/{len(universe)} vs standard_top10 "
            f"{len(B)}/{len(universe)}, discordant {len(A - B)} vs {len(B - A)}; Tango z {z:.2f}, "
            f"p {p2:.4f}; rejected under Holm: {holm['non-inferiority']}"]


def report(rows: list[dict]) -> str:
    ok = [r for r in rows if not r["error"]]
    tables = {r["name"] for r in ok if r["variant"] == "real"}
    for arm in AGENTS:  # only tables with all runs of both agent arms enter paired tests
        tables &= {r["name"] for r in ok if r["arm"] == arm and r["variant"] == "real"}
    tables &= {r["name"] for r in ok if r["arm"] == "standard_bonf" and r["variant"] == "real"}
    fs = found_sets(ok)
    total = sum(len(cd.KNOWN[n]) for n in tables)
    L = [f"tables complete {len(tables)} of {len(cd.NAMES)}, known relationships {total}"]
    for arm in ("agent", "agent_hidden", "standard_bonf", "standard_top10"):
        k = len({t for t in fs.get(arm, set()) if t[0] in tables})
        L.append(f"  {arm:15s} found {k}/{total}")
    L += primaries(ok, fs, tables)
    L.append("paired comparisons over known relationships (secondary):")
    for a, b in (("agent", "standard_top10"), ("agent", "standard_bonf"),
                 ("agent_hidden", "standard_top10"), ("agent", "agent_hidden")):
        L.append("  " + paired(fs, a, b, tables))
    L.append("null controls (every claim false):")
    for arm in ("agent", "agent_hidden", "standard_bonf", "agent_unchecked"):
        null = [r for r in ok if r["arm"] == arm and r["variant"] == "null"]
        if not null:
            continue
        x, n = sum(1 for r in null if r["n_confirmed"] > 0), len(null)
        hi = beta.ppf(0.975, x + 1, n - x) if x < n else 1.0
        L.append(f"  {arm:15s} runs with a false claim {x}/{n} (upper 95% {100 * hi:.0f}%), "
                 f"false claims {sum(r['n_confirmed'] for r in null)}")
    real = [r for r in ok if r["variant"] == "real"]
    L.append("secondary, per run on real tables (definitional pairs found, documented nulls claimed):")
    for arm in ("agent", "agent_hidden", "standard_bonf"):
        rs = [r for r in real if r["arm"] == arm]
        L.append(f"  {arm:15s} runs {len(rs)}  claims {sum(r['n_confirmed'] for r in rs)}  "
                 f"definitional {sum(len(r['definitional_found']) for r in rs)}  "
                 f"documented nulls {sum(len(r['documented_null_claimed']) for r in rs)}")
    L.append(f"errors {sum(1 for r in rows if r['error'])}  cost ${sum(r['cost_usd'] for r in rows):.2f}")
    return "\n".join(L)
