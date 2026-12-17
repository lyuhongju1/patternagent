"""Dependence tests for tables: a standard statistic between columns x (one or more, or the
row position) and one column y, calibrated by shuffling y's rows against x.

Used by the wide-table agent and its baselines (bench/WIDE_PLAN.md). Exploration p-values use
the same rule as the compression score (64 shuffles, empirical p with a Gaussian tail when the
real value beats every shuffle). Held-out confirmation uses a finite-sample valid Monte Carlo
permutation p, p = (1 + #shuffles at least as large) / (B + 1), with no Gaussian tail.

Statistics: dcor (distance correlation; any kind of dependence, multivariate x allowed),
linear (largest canonical correlation; |Pearson r| for two numeric columns), rank (the same on
ranks). Categorical columns are one-hot coded; rows missing any involved value are dropped.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from .null import _single_p, _stats
from .spec import data_hash

ROW = "__row__"  # pseudo-column: row position within the part
KINDS = ("dcor", "linear", "rank")
MAX_X = 3


def _encode(s: pd.Series) -> tuple[np.ndarray, np.ndarray, bool]:
    """Column -> (matrix n x d, valid mask, is_numeric). Categorical: one-hot."""
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        v = s.to_numpy(dtype=float)
        return v[:, None], ~np.isnan(v), True
    valid = s.notna().to_numpy()
    cats = pd.Categorical(s.where(s.notna(), None).astype("object"))
    codes = cats.codes
    oh = np.zeros((len(s), max(1, len(cats.categories))))
    oh[np.arange(len(s))[codes >= 0], codes[codes >= 0]] = 1.0
    return oh, valid, False


def _std(m: np.ndarray) -> np.ndarray:
    m = m - m.mean(0)
    sd = m.std(0)
    sd[sd == 0] = 1.0
    return m / sd


def _cancor(x: np.ndarray, y: np.ndarray) -> float:
    def basis(m):
        m = m - m.mean(0)
        m = m[:, m.std(0) > 0]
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


@dataclass(frozen=True)
class DepSpec:
    kind: str
    x: tuple
    y: str

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"statistic must be one of {list(KINDS)}, got {self.kind!r}")
        if not 1 <= len(self.x) <= MAX_X:
            raise ValueError(f"x must list 1 to {MAX_X} columns (or {ROW!r} alone)")
        if ROW in self.x and len(self.x) > 1:
            raise ValueError(f"{ROW!r} must be the only entry of x")
        if self.y in self.x or self.y == ROW:
            raise ValueError("y must be one column not in x")
        if len(set(self.x)) != len(self.x):
            raise ValueError("x has repeated columns")

    @classmethod
    def of(cls, kind, x, y) -> "DepSpec":
        x = [x] if isinstance(x, str) else list(x)
        return cls(str(kind), tuple(sorted(str(c) for c in x)), str(y))

    def to_dict(self) -> dict:
        return {"kind": self.kind, "x": list(self.x), "y": self.y}

    def label(self) -> str:
        return f"{self.kind}({', '.join(self.x)} ; {self.y})"

    def check(self, df: pd.DataFrame) -> None:
        missing = [c for c in (*self.x, self.y) if c != ROW and c not in df.columns]
        if missing:
            raise ValueError(f"unknown columns {missing}")


class _Prepared:
    """Statistic for one spec on one data part; stat(perm) evaluates y's rows permuted."""

    def __init__(self, spec: DepSpec, df: pd.DataFrame):
        spec.check(df)
        s = df.reset_index(drop=True)
        n = len(s)
        ok = np.ones(n, bool)
        xs, xnum = [], True
        for c in spec.x:
            if c == ROW:
                m, v, num = np.arange(n, dtype=float)[:, None], np.ones(n, bool), True
            else:
                m, v, num = _encode(s[c])
            xs.append(m)
            ok &= v
            xnum &= num
        my, vy, ynum = _encode(s[spec.y])
        ok &= vy
        self.m = int(ok.sum())
        if self.m < 20:
            raise ValueError(f"only {self.m} rows without missing values")
        x = np.hstack([m[ok] for m in xs])
        y = my[ok]
        self.kind = spec.kind
        if spec.kind == "rank":
            x = np.column_stack([rankdata(c) for c in x.T]) if xnum else x
            y = np.column_stack([rankdata(c) for c in y.T]) if ynum else y
        if spec.kind == "dcor":
            self.A, self.B = _centered_dist(_std(x)), _centered_dist(_std(y))
            self.vx = float((self.A * self.A).mean(dtype=np.float64))
            self.vy = float((self.B * self.B).mean(dtype=np.float64))
        else:
            self.x, self.y = x, y

    def stat(self, p=None) -> float:
        if self.kind in ("linear", "rank"):
            return _cancor(self.x, self.y if p is None else self.y[p])
        B = self.B if p is None else self.B[p][:, p]
        v = float((self.A * B).mean(dtype=np.float64))
        den = math.sqrt(self.vx * self.vy)
        return math.sqrt(max(v, 0.0) / den) if den > 0 else 0.0


@dataclass
class DepResult:
    spec: dict
    label: str
    data_hash: str
    stat: float
    null_mean: float
    excess: float          # stat - mean of the shuffles (positive = dependence)
    z: float
    p: float
    n_null: int
    exact: bool = False
    stage: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _rng(seed: int, spec: DepSpec, dh: str, *extra: str) -> np.random.Generator:
    keys = [spec.label(), dh, *extra]
    return np.random.default_rng([seed] + [zlib.crc32(k.encode()) for k in keys])


def evaluate_dep(spec: DepSpec, df: pd.DataFrame, *, n: int = 64, seed: int = 0,
                 stop_below: float | None = None, stage: str = "") -> DepResult:
    """Exploration: real statistic against n shuffles of y. p as for the compression score.
    stop_below: stop once a shuffle reaches the real value and 2/(n+1) >= stop_below (no
    decision at a threshold <= stop_below can change)."""
    dh = data_hash(df)
    pr = _Prepared(spec, df)
    rng = _rng(seed, spec, dh)
    real = pr.stat()
    vals, reached = [], False
    can_stop = stop_below is not None and 2 / (n + 1) >= stop_below
    for i in range(n):
        vals.append(pr.stat(rng.permutation(pr.m)))
        reached = reached or vals[-1] >= real
        if can_stop and i >= 1 and reached:
            break
    nulls = np.array(vals)
    st = _stats(-real, -nulls)  # _stats treats smaller as better
    return DepResult(spec.to_dict(), spec.label(), dh, real, float(nulls.mean()),
                     real - float(nulls.mean()), st["z"],
                     _single_p(st["p_emp"], st["p_gauss"], len(nulls)), len(nulls), stage=stage)


def evaluate_dep_exact(spec: DepSpec, df: pd.DataFrame, *, n: int, threshold: float,
                       seed: int = 0, stage: str = "confirm") -> DepResult:
    """Held-out: Monte Carlo permutation p = (1 + count) / (n + 1), count = shuffles with a
    statistic at least as large as the real one. Valid in finite samples when y's rows are
    exchangeable given x. Stops once the threshold can no longer be reached; the decision is
    then final, but p is only a lower bound (extra["stopped"] is True) and must not be reported
    as a p-value."""
    dh = data_hash(df)
    pr = _Prepared(spec, df)
    rng = _rng(seed, spec, dh, "exact")
    real = pr.stat()
    max_count = threshold * (n + 1) - 1
    vals, count = [], 0
    for _ in range(n):
        v = pr.stat(rng.permutation(pr.m))
        vals.append(v)
        count += v >= real
        if count > max_count + 1e-12:
            break
    nl = np.array(vals)
    sd = float(nl.std(ddof=1)) if len(nl) > 1 else 0.0
    return DepResult(spec.to_dict(), spec.label(), dh, real, float(nl.mean()),
                     real - float(nl.mean()), (real - float(nl.mean())) / sd if sd > 0 else 0.0,
                     (1 + count) / (n + 1), len(nl), exact=True, stage=stage,
                     extra={"n_planned": n, "count": count, "stopped": len(nl) < n})


def pairs_screen(df: pd.DataFrame, kind: str = "dcor", *, n: int = 64, seed: int = 0,
                 stop_below: float | None = None) -> list[DepResult]:
    """Every column against row position, and every column pair (x before y in column order).
    A pair with too few rows filled in both columns cannot be tested; it is kept as a result
    with p = 1 (so it still counts as a test) and the reason in extra."""
    cols = [str(c) for c in df.columns]
    specs = [DepSpec.of(kind, ROW, c) for c in cols]
    specs += [DepSpec.of(kind, a, b) for i, a in enumerate(cols) for b in cols[i + 1:]]
    dh = data_hash(df)
    out = []
    for s in specs:
        try:
            out.append(evaluate_dep(s, df, n=n, seed=seed, stop_below=stop_below, stage="screen"))
        except ValueError as e:
            if "rows without missing values" not in str(e):
                raise
            out.append(DepResult(s.to_dict(), s.label(), dh, 0.0, 0.0, 0.0, 0.0, 1.0, 0,
                                 stage="screen", extra={"untestable": str(e)}))
    return out


def exact_n(k: int, alpha: float, mult: int = 2, minimum: int = 500) -> int:
    """Shuffles for held-out confirmation of k candidates at alpha / k (one statistic)."""
    return max(minimum, math.ceil(mult * k / alpha))
