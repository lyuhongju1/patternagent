"""Baselines for the WP2 comparison (see bench/COMPARE_PLAN.md).

1. Exhaustive battery: every test of the kinds the agent uses, over all columns, with the
   same compression score, Bonferroni over the whole battery, and the same held-out
   confirmation (`run_survey` with `battery_fn=exhaustive_battery`).
2. Standard dependence screens: one statistic per arm (linear, rank, dcor, hsic, mi) over all
   column pairs and every column against row position. Same split, same shuffle null
   calibration as the compression score (64 shuffles, empirical p with a Gaussian tail),
   Bonferroni over the screen's tests on the exploration part, then a frozen re-test of the
   candidates on the held-out part at alpha / n_candidates.
"""
from __future__ import annotations

import zlib
from itertools import combinations, permutations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.special import digamma
from scipy.stats import rankdata

from patternagent.core.null import _single_p, _stats
from patternagent.core.spec import NullSpec, TransformSpec

ALPHA = 0.01
N_SHUFFLES = 64
INDEX = "__row__"  # pseudo-column: row position within the part


# ---- 1. exhaustive battery -------------------------------------------------------------------

def exhaustive_battery(data, n_min=None) -> list[tuple[TransformSpec, NullSpec]]:
    df = pd.DataFrame(data)
    cols = list(df.columns)
    n_short = min(len(df), n_min) if n_min else len(df)
    bat = [(TransformSpec.of("identity"), NullSpec("permute_rows"))]
    for a in cols:  # row order of one column
        bat.append((TransformSpec.of(("select", {"cols": [a]})), NullSpec("permute_rows")))
    for a in cols:  # depends: sort by a, keep the rest
        bat.append((TransformSpec.of(("sort_by", {"by": [a]})), NullSpec("permute_column", {"col": a})))
    for a, b in permutations(cols, 2):  # link, both directions, coarse and fine sort keys
        for bins in (4, 16):
            bat.append((TransformSpec.of(("sort_by", {"by": [a], "keep": [b], "bins": bins})),
                        NullSpec("permute_column", {"col": a})))
    for a, b in combinations(cols, 2):  # two-key sorts: does the pair {a, b} order c?
        for c in cols:
            if c in (a, b):
                continue
            for bins in (2, 4):
                bat.append((TransformSpec.of(("sort_by", {"by": [a, b], "keep": [c], "bins": bins})),
                            NullSpec("permute_columns", {"cols": [a, b]})))
    for size in (2, 3):  # clusters on every pair and triple, the rest kept
        for on in combinations(cols, size):
            keep = [c for c in cols if c not in on]
            for k in (2, 4):
                if n_short < 40 * k:
                    continue
                bat.append((TransformSpec.of(("cluster", {"k": k, "on": list(on), "keep": keep})),
                            NullSpec("permute_columns", {"cols": list(on)})))
    return bat


# ---- 2. dependence screens -------------------------------------------------------------------

def _encode(s: pd.Series) -> tuple[np.ndarray, np.ndarray, bool]:
    """Column -> (matrix n x d, valid mask, is_numeric). Categorical: one-hot."""
    if s.name == INDEX:
        v = np.arange(len(s), dtype=float)
        return v[:, None], np.ones(len(s), bool), True
    num = pd.to_numeric(s, errors="coerce") if s.dtype != object else None
    if num is not None and num.notna().sum() >= 0.5 * s.notna().sum():
        v = num.to_numpy(float)
        return v[:, None], ~np.isnan(v), True
    valid = s.notna().to_numpy()
    cats = pd.Categorical(s.where(s.notna(), None))
    oh = np.zeros((len(s), len(cats.categories)))
    codes = cats.codes
    oh[np.arange(len(s))[codes >= 0], codes[codes >= 0]] = 1.0
    return oh, valid, False


def _std(m: np.ndarray) -> np.ndarray:
    m = m - m.mean(0)
    sd = m.std(0)
    sd[sd == 0] = 1.0
    return m / sd


def _ranks(m: np.ndarray, numeric: bool) -> np.ndarray:
    return np.column_stack([rankdata(c) for c in m.T]) if numeric else m


def _cancor(x: np.ndarray, y: np.ndarray) -> float:
    """Largest canonical correlation (|Pearson r| for two numeric columns)."""
    def basis(m):
        m = m - m.mean(0)
        keep = m.std(0) > 0
        m = m[:, keep]
        if m.shape[1] == 0:
            return None
        q, r = np.linalg.qr(m)
        d = np.abs(np.diag(r)) > 1e-9 * max(1.0, np.abs(np.diag(r)).max())
        return q[:, d]
    qx, qy = basis(x), basis(y)
    if qx is None or qy is None or qx.shape[1] == 0 or qy.shape[1] == 0:
        return 0.0
    return float(min(1.0, np.linalg.svd(qx.T @ qy, compute_uv=False)[0]))


def _centered_dist(m: np.ndarray) -> np.ndarray:
    d = cdist(m, m)
    return (d - d.mean(0) - d.mean(1)[:, None] + d.mean()).astype(np.float32)


def _centered_gauss(m: np.ndarray) -> np.ndarray:
    d2 = cdist(m, m, "sqeuclidean")
    med = np.median(d2[np.triu_indices(len(m), 1)])
    k = np.exp(-d2 / (med if med > 0 else 1.0))
    return (k - k.mean(0) - k.mean(1)[:, None] + k.mean()).astype(np.float32)


KSG_K = 10  # neighbours; 3 (a common default) has about a third of the power here, same cost


def _ksg(x: np.ndarray, y: np.ndarray, k: int = KSG_K) -> float:
    """Kraskov-Stoegbauer-Grassberger mutual information (estimator 1), max norm."""
    n = len(x)
    xy = np.hstack([x, y])
    eps = cKDTree(xy).query(xy, k + 1, p=np.inf)[0][:, -1]
    r = np.nextafter(eps, 0)
    nx = cKDTree(x).query_ball_point(x, r, p=np.inf, return_length=True) - 1
    ny = cKDTree(y).query_ball_point(y, r, p=np.inf, return_length=True) - 1
    return float(digamma(k) + digamma(n) - np.mean(digamma(nx + 1) + digamma(ny + 1)))


class _Pair:
    """Prepared statistic for one column pair; `stat(perm)` evaluates y permuted by perm."""

    def __init__(self, kind: str, x, y, rng):
        self.kind = kind
        if kind == "linear":
            self.x, self.y = x[0], y[0]
        elif kind == "rank":
            self.x, self.y = _ranks(*x), _ranks(*y)
        elif kind == "dcor":
            self.A, self.B = _centered_dist(_std(x[0])), _centered_dist(_std(y[0]))
            self.vx = float((self.A * self.A).mean(dtype=np.float64))
            self.vy = float((self.B * self.B).mean(dtype=np.float64))
        elif kind == "hsic":
            self.A, self.B = _centered_gauss(_std(x[0])), _centered_gauss(_std(y[0]))
        elif kind == "mi":  # copula transform, tiny jitter to break ties (as in common practice)
            def prep(m, numeric):
                m = _ranks(m, numeric) / len(m) if numeric else m.astype(float)
                return m + 1e-10 * rng.standard_normal(m.shape)
            self.x, self.y = prep(*x), prep(*y)
        else:
            raise ValueError(kind)

    def stat(self, p=None) -> float:
        k = self.kind
        if k in ("linear", "rank"):
            return _cancor(self.x, self.y if p is None else self.y[p])
        if k == "mi":
            return _ksg(self.x, self.y if p is None else self.y[p])
        B = self.B if p is None else self.B[p][:, p]
        v = float((self.A * B).mean(dtype=np.float64))
        if k == "dcor":
            den = np.sqrt(self.vx * self.vy)
            return float(np.sqrt(max(v, 0.0) / den)) if den > 0 else 0.0
        return float(v)


def _prep(df: pd.DataFrame, a: str, b: str, kind: str, rng):
    s = df.reset_index(drop=True)
    sa = pd.Series(np.arange(len(s)), name=INDEX) if a == INDEX else s[a]
    sb = s[b]
    ma, va, na = _encode(sa)
    mb, vb, nb = _encode(sb)
    ok = va & vb
    return _Pair(kind, (ma[ok], na), (mb[ok], nb), rng), int(ok.sum())


def screen_test(df: pd.DataFrame, a: str, b: str, kind: str, seed: int, n: int = N_SHUFFLES,
                early_stop: bool = False) -> dict:
    """Statistic for (a, b) against n shuffles of b's rows. Larger statistic = more
    dependence; scored with the same p-value rule as the compression tests. early_stop: stop
    once a shuffle reaches the real value (p >= 2/(n+1) > alpha then; decisions unchanged)."""
    rng = np.random.default_rng([seed, zlib.crc32(f"{kind}|{a}|{b}".encode())])
    pair, m = _prep(df, a, b, kind, rng)
    real = pair.stat()
    vals, reached = [], False
    for i in range(n):
        vals.append(pair.stat(rng.permutation(m)))
        reached = reached or vals[-1] >= real
        if early_stop and i >= 1 and reached and 2 / (n + 1) >= ALPHA:
            break
    nulls = np.array(vals)
    st = _stats(-real, -nulls)  # _stats treats smaller as better
    return {"a": a, "b": b, "stat": real, "z": st["z"], "excess": real - float(nulls.mean()),
            "p": _single_p(st["p_emp"], st["p_gauss"], len(nulls)), "n_null": len(nulls)}


def screen_tests(cols: list[str]) -> list[tuple[str, str]]:
    return [(INDEX, c) for c in cols] + list(combinations(cols, 2))


def run_screen(adapter, data, kind: str, *, heldout_frac=0.3, alpha=ALPHA, seed=0,
               early_stop=False) -> dict:
    explore, heldout, info = adapter.split(data, heldout_frac, seed)
    tests = screen_tests(list(pd.DataFrame(data).columns))
    res = [screen_test(explore, a, b, kind, seed, early_stop=early_stop) for a, b in tests]
    thr = alpha / len(tests)
    cands = [r for r in res if r["excess"] > 0 and r["p"] < thr]
    conf = []
    for c in cands:
        h = screen_test(heldout, c["a"], c["b"], kind, seed + 1, early_stop=early_stop)
        if h["excess"] > 0 and h["p"] < alpha / len(cands):
            conf.append({"a": c["a"], "b": c["b"], "explore_p": c["p"], "heldout_p": h["p"],
                         "heldout_z": h["z"]})
    return {"n_tests": len(tests), "threshold": thr, "n_candidates": len(cands),
            "confirmed": conf}


def screen_claim(c: dict):
    """A confirmed screen pair as a claim in table_criteria's terms."""
    if c["a"] == INDEX:
        return "row_order", None
    return "link", frozenset([c["a"], c["b"]])
