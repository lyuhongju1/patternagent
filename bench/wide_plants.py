"""Planted-pattern generators for the wide-table benchmark (bench/WIDE_PLAN.md).

Every dataset is n rows of 40 mixed-type columns with neutral names (c01..c40, assigned in a
random order per dataset, so a name carries no information). The background is not clean:
four pairs of normal columns are linearly linked (r = 0.5). These background links are true
structure (claims about them count as true, never as detections) and act as decoys: a
column that the survey flags may belong to the background rather than to the plant.

A plant overwrites two or three other normal columns (one categorical column for catmean)
with the same six kinds of structure as the six-column benchmark (bench/table_plants.py),
so the frozen claim criteria (bench/table_criteria.py) apply unchanged. Noise datasets have
the background and no plant.

Each generator takes (strength, rng, n) and returns (df, truth) with the same keys as
table_plants: pairs, sets, row_order, planted (plus background, for reference).
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

N_DEFAULT = 2000
N_COLS = 40
KINDS = ["gauss"] * 16 + ["t3"] * 6 + ["cat"] * 6 + ["int"] * 6 + ["logn"] * 6
N_BACKGROUND = 4
R_BACKGROUND = 0.5


def _col(kind, rng, n, lumpy=False):
    if kind == "gauss":
        return rng.standard_normal(n)
    if kind == "t3":
        return rng.standard_t(3, n)
    if kind == "cat":
        if lumpy:
            return rng.choice(np.array(list("abcdefghijkl")), n, p=np.r_[0.6, 0.2, np.full(10, 0.02)])
        return rng.choice(np.array(["p", "q", "r", "s"]), n, p=[0.4, 0.3, 0.2, 0.1])
    if kind == "int":
        return np.where(rng.random(n) < 0.8, 0, rng.integers(1, 50, n)) if lumpy else rng.integers(0, 5, n)
    if kind == "logn":
        return np.round(rng.lognormal(0, 1.5, n)) if lumpy else rng.lognormal(0, 1, n)
    raise ValueError(kind)


class _Table:
    """Columns by internal id (0..39, kind KINDS[i]); names assigned at the end."""

    def __init__(self, rng, n, lumpy=False):
        self.rng, self.n = rng, n
        self.cols = [_col(k, rng, n, lumpy) for k in KINDS]
        gauss = [i for i, k in enumerate(KINDS) if k == "gauss"]
        pick = rng.permutation(gauss)
        self.free_gauss = list(pick[2 * N_BACKGROUND:])
        self.bg = [tuple(pick[2 * j:2 * j + 2]) for j in range(N_BACKGROUND)]
        for a, b in self.bg:
            self.cols[b] = R_BACKGROUND * self.cols[a] + np.sqrt(1 - R_BACKGROUND ** 2) * rng.standard_normal(n)
        self.names = [f"c{j + 1:02d}" for j in rng.permutation(N_COLS)]

    def gauss(self, k):
        """k normal columns not used by the background."""
        out, self.free_gauss = self.free_gauss[:k], self.free_gauss[k:]
        return out

    def cat(self):
        return int(self.rng.choice([i for i, k in enumerate(KINDS) if k == "cat"]))

    def finish(self, pairs=(), sets=(), row_order=False, planted=None):
        nm = self.names
        df = pd.DataFrame({nm[i]: self.cols[i] for i in np.argsort(nm)})  # columns in name order
        bg = [sorted([nm[a], nm[b]]) for a, b in self.bg]
        pairs = [sorted(nm[i] for i in p) for p in pairs]
        sets = [sorted(nm[i] for i in s) for s in sets] or list(pairs)
        return df, {"pairs": bg + pairs, "sets": bg + sets, "row_order": row_order,
                    "planted": sorted(nm[i] for i in planted) if planted else None,
                    "background": bg}


# ---- noise (background only) ---------------------------------------------------------------

def noise_mixed(strength, rng, n=N_DEFAULT):
    return _Table(rng, n).finish()


def noise_missing(strength, rng, n=N_DEFAULT):
    """10 % of cells missing at random in every column."""
    t = _Table(rng, n)
    for i, k in enumerate(KINDS):
        s = pd.Series(t.cols[i], dtype="object" if k == "cat" else "float")
        s[rng.random(n) < 0.1] = None if k == "cat" else np.nan
        t.cols[i] = s.to_numpy()
    return t.finish()


def noise_lumpy(strength, rng, n=N_DEFAULT):
    """Strong marginal structure (rare categories, heavy ties, bimodal normals), no plant."""
    t = _Table(rng, n, lumpy=True)
    for i in t.gauss(4):
        t.cols[i] = np.where(rng.random(n) < 0.5, -3.0, 3.0) + 0.3 * rng.standard_normal(n)
    return t.finish()


# ---- plants --------------------------------------------------------------------------------

def linear(r, rng, n=N_DEFAULT):
    t = _Table(rng, n)
    a, b = t.gauss(2)
    t.cols[b] = r * t.cols[a] + np.sqrt(1 - r * r) * rng.standard_normal(n)
    return t.finish(pairs=[(a, b)], planted=(a, b))


def nonmono(s, rng, n=N_DEFAULT):
    t = _Table(rng, n)
    a, b = t.gauss(2)
    t.cols[b] = s * (t.cols[a] ** 2 - 1) / np.sqrt(2) + rng.standard_normal(n)
    return t.finish(pairs=[(a, b)], planted=(a, b))


def catmean(d, rng, n=N_DEFAULT):
    t = _Table(rng, n)
    c, (b,) = t.cat(), t.gauss(1)
    mu = dict(zip("pqrs", rng.permutation([-1.5, -0.5, 0.5, 1.5])))
    t.cols[b] = d * np.array([mu[v] for v in t.cols[c]]) + rng.standard_normal(n)
    return t.finish(pairs=[(c, b)], planted=(c, b))


def groups(s, rng, n=N_DEFAULT):
    t = _Table(rng, n)
    aff = t.gauss(3)
    g = rng.integers(0, 3, n)
    shift = rng.standard_normal((3, 3))
    shift -= shift.mean(0)
    shift /= shift.std(0)
    for j, k in enumerate(aff):
        t.cols[k] = t.cols[k] + s * shift[g, j]
    return t.finish(pairs=list(combinations(aff, 2)), planted=aff)


def xor(s, rng, n=N_DEFAULT):
    t = _Table(rng, n)
    a, b, c = t.gauss(3)
    t.cols[c] = s * np.sign(t.cols[a]) * np.sign(t.cols[b]) + rng.standard_normal(n)
    return t.finish(sets=[(a, b, c)], planted=(a, b, c))


def drift(s, rng, n=N_DEFAULT):
    t = _Table(rng, n)
    (a,) = t.gauss(1)
    t.cols[a] = s * (np.linspace(0, 1, n) - 0.5) + rng.standard_normal(n)
    return t.finish(row_order=True)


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
