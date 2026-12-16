"""Planted-pattern generators for the Table benchmark.

Every dataset is n rows of six mixed-type columns. The base table has independent columns;
a plant overwrites some of them. Column order is shuffled per dataset so that a column's
position (which decides the survey's cluster halves) carries no information.

Each generator takes (strength, rng, n) and returns (df, truth) where truth has
    pairs     : list of column pairs that are pairwise dependent
    sets      : list of minimal jointly dependent column sets (pairs included)
    row_order : whether the values depend on row position
    planted   : the planted pair or set (for the detection criterion)
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

N_DEFAULT = 2000
COLS = ["g1", "g2", "cat", "int", "logn", "g3"]


def _base(rng, n):
    return {
        "g1": rng.standard_normal(n),
        "g2": rng.standard_t(3, n),
        "cat": rng.choice(np.array(["p", "q", "r", "s"]), n, p=[0.4, 0.3, 0.2, 0.1]),
        "int": rng.integers(0, 5, n),
        "logn": rng.lognormal(0, 1, n),
        "g3": rng.standard_normal(n),
    }


def _finish(cols, rng, pairs=(), sets=(), row_order=False, planted=None):
    order = rng.permutation(len(COLS))
    df = pd.DataFrame({COLS[i]: cols[COLS[i]] for i in order})
    pairs = [sorted(p) for p in pairs]
    sets = [sorted(s) for s in sets] or [p for p in pairs]
    return df, {"pairs": pairs, "sets": sets, "row_order": row_order,
                "planted": sorted(planted) if planted else None}


# ---- noise (nothing to find) ---------------------------------------------------------------

def noise_mixed(strength, rng, n=N_DEFAULT):
    return _finish(_base(rng, n), rng)


def noise_missing(strength, rng, n=N_DEFAULT):
    """10 % of cells missing at random in every column."""
    c = _base(rng, n)
    out = {}
    for k, v in c.items():
        s = pd.Series(v, dtype="object" if k == "cat" else "float")
        s[rng.random(n) < 0.1] = None if k == "cat" else np.nan
        out[k] = s.to_numpy()
    return _finish(out, rng)


def noise_lumpy(strength, rng, n=N_DEFAULT):
    """Strong marginal structure, no dependence: bimodal, heavy ties, rare categories."""
    c = _base(rng, n)
    c["g1"] = np.where(rng.random(n) < 0.5, -3.0, 3.0) + 0.3 * rng.standard_normal(n)
    c["logn"] = np.round(rng.lognormal(0, 1.5, n))
    c["cat"] = rng.choice(np.array(list("abcdefghijkl")), n,
                          p=np.r_[0.6, 0.2, np.full(10, 0.02)])
    c["int"] = np.where(rng.random(n) < 0.8, 0, rng.integers(1, 50, n))
    return _finish(c, rng)


# ---- plants --------------------------------------------------------------------------------

def linear(r, rng, n=N_DEFAULT):
    c = _base(rng, n)
    c["g3"] = r * c["g1"] + np.sqrt(1 - r * r) * rng.standard_normal(n)
    return _finish(c, rng, pairs=[("g1", "g3")], planted=("g1", "g3"))


def nonmono(s, rng, n=N_DEFAULT):
    """g3 depends on g1 through (g1^2 - 1): zero correlation, real dependence."""
    c = _base(rng, n)
    c["g3"] = s * (c["g1"] ** 2 - 1) / np.sqrt(2) + rng.standard_normal(n)
    return _finish(c, rng, pairs=[("g1", "g3")], planted=("g1", "g3"))


def catmean(d, rng, n=N_DEFAULT):
    """The mean of g3 depends on the category."""
    c = _base(rng, n)
    mu = dict(zip("pqrs", rng.permutation([-1.5, -0.5, 0.5, 1.5])))
    c["g3"] = d * np.array([mu[v] for v in c["cat"]]) + rng.standard_normal(n)
    return _finish(c, rng, pairs=[("cat", "g3")], planted=("cat", "g3"))


def groups(s, rng, n=N_DEFAULT):
    """A hidden 3-group label shifts g1, g2, g3 (shift sizes drawn per dataset)."""
    c = _base(rng, n)
    g = rng.integers(0, 3, n)
    aff = ["g1", "g2", "g3"]
    shift = rng.standard_normal((3, 3))
    shift -= shift.mean(0)
    shift /= shift.std(0)
    for j, k in enumerate(aff):
        c[k] = c[k] + s * shift[g, j]
    return _finish(c, rng, pairs=list(combinations(aff, 2)), planted=aff)


def xor(s, rng, n=N_DEFAULT):
    """g3 depends on sign(g1) * sign(g2): each pair is independent, the triple is not."""
    c = _base(rng, n)
    c["g3"] = s * np.sign(c["g1"]) * np.sign(c["g2"]) + rng.standard_normal(n)
    return _finish(c, rng, sets=[("g1", "g2", "g3")], planted=("g1", "g2", "g3"))


def drift(s, rng, n=N_DEFAULT):
    """g3 drifts along the row order by s noise-sd in total; no column depends on another."""
    c = _base(rng, n)
    c["g3"] = s * (np.linspace(0, 1, n) - 0.5) + rng.standard_normal(n)
    return _finish(c, rng, row_order=True)


NOISE = {"noise_mixed": noise_mixed, "noise_missing": noise_missing, "noise_lumpy": noise_lumpy}
PLANTS = {"linear": linear, "nonmono": nonmono, "catmean": catmean, "groups": groups,
          "xor": xor, "drift": drift}
STRENGTHS = {
    "linear": [0.05, 0.1, 0.15, 0.2, 0.3],
    "nonmono": [0.1, 0.2, 0.3, 0.5, 0.8],
    "catmean": [0.05, 0.1, 0.2, 0.3, 0.5],
    "groups": [0.2, 0.3, 0.5, 0.8, 1.2],
    "xor": [0.3, 0.5, 0.8, 1.2, 2.0],
    "drift": [0.25, 0.5, 1.0, 1.5, 2.0],
}
