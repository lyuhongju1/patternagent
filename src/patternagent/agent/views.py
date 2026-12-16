"""Unlogged exploratory views for the necessity study (bench/NECESSITY_PLAN.md).

A view is a summary of the exploration rows shown to the agent as plain text, the way a code
sandbox or a profiling report would show it. It is not a test: nothing here enters the test
ledger, so a correction over the logged tests does not count what the view searched. Every
function takes only the exploration rows; the held-out rows never reach this module.

Kinds
  pairs    association of every column pair (absolute Spearman on rank codes), 50 strongest
  triples  every response y on every pair of other columns (a, b), linear fit on rank codes
           with the a*b interaction, ranked by the gain in R^2 over the better single
           predictor; 50 strongest, with a naive F-test p-value for that gain
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

TOP = 50


def _codes(df: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            v = s.rank(pct=True)
        else:
            v = s.astype("category").cat.codes.replace(-1, np.nan).astype(float)
            v = v.rank(pct=True)
        out[str(c)] = v.fillna(0.5).to_numpy(dtype=float)
    return pd.DataFrame(out)


def pairs(explore: pd.DataFrame, top: int = TOP) -> list[dict]:
    X = _codes(explore)
    n = len(X)
    rho = np.corrcoef(X.to_numpy().T)
    cols = list(X.columns)
    rows = []
    for i, j in combinations(range(len(cols)), 2):
        r = float(np.nan_to_num(rho[i, j]))
        t = r * np.sqrt(max(n - 2, 1) / max(1e-12, 1 - r * r))
        rows.append({"a": cols[i], "b": cols[j], "rho": round(r, 3),
                     "p": float(f"{2 * stats.t.sf(abs(t), n - 2):.3g}")})
    rows.sort(key=lambda d: -abs(d["rho"]))
    return rows[:top]


def _r2(y, Xd):
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    res = y - Xd @ beta
    tss = ((y - y.mean()) ** 2).sum()
    return 1 - (res ** 2).sum() / tss if tss > 0 else 0.0


def triples(explore: pd.DataFrame, top: int = TOP) -> list[dict]:
    X = _codes(explore)
    n, cols = len(X), list(X.columns)
    A = {c: X[c].to_numpy() - X[c].mean() for c in cols}
    one = np.ones(n)
    single = {(y, a): _r2(A[y], np.column_stack([one, A[a]])) for y in cols for a in cols if a != y}
    rows = []
    for y in cols:
        others = [c for c in cols if c != y]
        for a, b in combinations(others, 2):
            full = _r2(A[y], np.column_stack([one, A[a], A[b], A[a] * A[b]]))
            base = max(single[(y, a)], single[(y, b)])
            gain = full - base
            df2 = n - 4
            f = (gain / 2) / max(1e-12, (1 - full) / df2)
            rows.append({"y": y, "a": a, "b": b, "r2": round(float(full), 3),
                         "gain": round(float(gain), 4),
                         "p": float(f"{stats.f.sf(f, 2, df2):.3g}")})
    rows.sort(key=lambda d: -d["gain"])
    return rows[:top]


def _dtriples_cached(rows: pd.DataFrame) -> list[dict]:
    """dtriples, read from the directory in PATTERNAGENT_VIEWS_CACHE when computed before the
    run (keyed by the data hash of the rows shown), else computed and stored there."""
    import json
    import os
    from pathlib import Path
    from ..core.spec import data_hash
    d = os.environ.get("PATTERNAGENT_VIEWS_CACHE")
    f = Path(d) / f"dtriples_{data_hash(rows)}.json" if d else None
    if f is not None and f.exists():
        return json.loads(f.read_text())
    body = dtriples(rows)
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(body))
    return body


def profile(explore: pd.DataFrame, kind: str, part: str = "the exploration part") -> str:
    if kind == "pairs":
        body, what = pairs(explore), ("the strongest pairwise associations (absolute Spearman "
                                      "on rank codes), from every column pair")
    elif kind == "triples":
        body, what = triples(explore), ("the strongest joint effects of two columns on a third "
                                        "(gain in R^2 over the better single column, linear fit "
                                        "with an interaction on rank codes), from every such "
                                        "triple")
    elif kind == "dtriples":
        body, what = _dtriples_cached(explore), ("the strongest joint effects of two columns on "
                                                 "a third (gain in distance correlation of the "
                                                 "third on the two jointly over the better single "
                                                 "column, the statistic of the dcor test), from "
                                                 "every such triple")
    else:
        raise ValueError(kind)
    import json
    return (f"Exploratory profile of {part}, computed by code like a quick look "
            f"in a notebook. These are not tests and do not count as tests. It lists {what}, "
            f"{len(body)} rows:\n" + "\n".join(json.dumps(r) for r in body))


# ---- dtriples: the agent's own statistic (necessity pilot 3) ---------------------------------

DT_ROWS = 500  # fixed subsample of the rows shown, so the search over every triple stays cheap


def _sqdist(df: pd.DataFrame) -> tuple[dict, dict]:
    """Per column: squared Euclidean distances of its standardized encoding (as the dcor test
    encodes it, core.dependence._encode and _std), and its valid-row mask."""
    from scipy.spatial.distance import cdist
    from ..core.dependence import _encode, _std
    D, V = {}, {}
    for c in df.columns:
        m, v, _ = _encode(df[c])
        m = np.where(np.isnan(m), 0.0, m)
        D[str(c)] = (cdist(_std(m), _std(m)) ** 2).astype(np.float32)
        V[str(c)] = v
    return D, V


def _cen(M: np.ndarray) -> np.ndarray:
    """Double centering of a symmetric matrix, in place."""
    r = M.mean(0)
    M -= r
    M -= r[:, None]
    M += r.mean()
    return M


def _dcor_sq(Dx2: np.ndarray, Dy2: np.ndarray) -> float:
    """Distance correlation from squared distances (the dcor test's statistic)."""
    A, B = _cen(np.sqrt(Dx2)), _cen(np.sqrt(Dy2))
    v, vx, vy = float(np.vdot(A, B)), float(np.vdot(A, A)), float(np.vdot(B, B))
    return float(np.sqrt(max(v, 0.0) / np.sqrt(vx * vy))) if vx > 0 and vy > 0 else 0.0


def dtriples(rows: pd.DataFrame, top: int = TOP, seed: int = 0) -> list[dict]:
    """Every response y on every pair (a, b) of other columns, ranked by the gain in distance
    correlation of y on (a, b) jointly over the better of y on a and y on b. Distance
    correlation as the agent's dcor test computes it (one-hot categoricals, standardized
    features, rows missing an involved value dropped; features are standardized over the rows
    shown rather than over each triple's complete rows), on a fixed subsample of DT_ROWS rows."""
    df = rows.reset_index(drop=True)
    if len(df) > DT_ROWS:
        df = df.iloc[np.sort(np.random.default_rng(seed).choice(len(df), DT_ROWS, replace=False))]
        df = df.reset_index(drop=True)
    D, V = _sqdist(df)
    cols = list(D)
    full = {c: bool(V[c].all()) for c in cols}
    buf = np.empty_like(D[cols[0]])

    def joint(y, a, b, By=None, vy=None):
        k = V[y] & V[a] & V[b] if b is not None else V[y] & V[a]
        if k.sum() < 20:
            return None
        if By is not None and full[a] and (b is None or full[b]):
            if b is None:
                np.copyto(buf, D[a])
            else:
                np.add(D[a], D[b], out=buf)
            np.sqrt(buf, out=buf)
            A = _cen(buf)
            vx = float(np.vdot(A, A))
            return float(np.sqrt(max(float(np.vdot(A, By)), 0.0) / np.sqrt(vx * vy))) if vx > 0 and vy > 0 else 0.0
        ix = np.ix_(k, k)
        return _dcor_sq(D[a][ix] + (D[b][ix] if b is not None else 0), D[y][ix])

    out = []
    for y in cols:
        By = _cen(np.sqrt(D[y])) if full[y] else None
        vy = float(np.vdot(By, By)) if By is not None else None
        others = [c for c in cols if c != y]
        single = {a: joint(y, a, None, By, vy) or 0.0 for a in others}
        for a, b in combinations(others, 2):
            j = joint(y, a, b, By, vy)
            if j is not None:
                out.append((j - max(single[a], single[b]), j, y, a, b))
    out.sort(key=lambda t: -t[0])
    return [{"y": y, "a": a, "b": b, "dcor_joint": round(j, 4), "gain": round(g, 4)}
            for g, j, y, a, b in out[:top]]
