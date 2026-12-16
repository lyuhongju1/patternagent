"""Table adapter: rows x columns of mixed types (pandas DataFrame).

Serialization: every output column is symbolized on its own (equal-frequency bins for numeric
columns with many values, frequency-ranked codes otherwise) and the columns are written one
after another. Coding column by column means a score only sees structure that the transform
has turned into an ordering within columns, e.g. "after sorting rows by a, column b is
smooth". Held-out part is a random subset of rows (original order kept within each part).
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from ..core.serialize import symbolize
from ..core.spec import NullSpec, TransformSpec
from .base import Adapter, NullModel, Transform

MAX_PAIR_COLUMNS = 12  # survey includes all column pairs up to this many columns


def _df(x) -> pd.DataFrame:
    if not isinstance(x, pd.DataFrame):
        raise ValueError(f"table data must be a pandas DataFrame, got {type(x).__name__}")
    return x


def _cols(df: pd.DataFrame, cols) -> list:
    cols = list(cols)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"unknown columns {missing}; available: {list(df.columns)}")
    return cols


def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _symbols(s: pd.Series, k: int) -> np.ndarray:
    """One column -> symbols 0..k-1, k for missing."""
    if _is_numeric(s) and s.nunique(dropna=True) > k:
        return symbolize(s.to_numpy(dtype=float), k)
    # categorical or few distinct values: frequency-ranked codes, rare ones merged into k-1
    out = np.full(len(s), k, dtype=np.uint8)
    ok = s.notna().to_numpy()
    if ok.any():
        vc = s[ok].astype(str).value_counts(sort=True)
        rank = {v: min(i, k - 1) for i, v in enumerate(sorted(vc.index, key=lambda v: (-vc[v], v)))}
        out[ok] = s[ok].astype(str).map(rank).to_numpy(dtype=np.uint8)
    return out


def _sort_key(s: pd.Series, coarse_bins: int | None) -> np.ndarray:
    if coarse_bins is None:
        if _is_numeric(s):
            return s.to_numpy(dtype=float)
        return _symbols(s, 255).astype(float)
    return _symbols(s, coarse_bins).astype(float)


# ---- transforms ----------------------------------------------------------------------------

def _identity(df):
    return _df(df)


def _select(df, cols):
    df = _df(df)
    return df[_cols(df, cols)]


def _sort_by(df, by, keep=None, bins: int = 4):
    """Sort rows by the columns in `by` (all but the last coarse-binned into `bins` levels,
    the last by value; ties keep the current order), then keep `keep` (default: all columns
    not in `by`)."""
    df = _df(df)
    by = _cols(df, by)
    if not by:
        raise ValueError("sort_by needs at least one column in `by`")
    keep = [c for c in df.columns if c not in by] if keep is None else _cols(df, keep)
    keys = [_sort_key(df[c], bins if i < len(by) - 1 else None) for i, c in enumerate(by)]
    order = np.lexsort(keys[::-1])  # lexsort uses the last key as primary
    return df.iloc[order][keep]


def _numeric_matrix(df: pd.DataFrame) -> np.ndarray:
    """Rank-transform each column to [0, 1] (categoricals by code), missing -> 0.5."""
    cols = []
    for c in df.columns:
        s = df[c]
        v = s.rank(pct=True).to_numpy(dtype=float) if _is_numeric(s) else \
            pd.Series(_symbols(s, 255)).rank(pct=True).to_numpy(dtype=float)
        cols.append(np.nan_to_num(v, nan=0.5))
    return np.column_stack(cols)


def _on_keep(df: pd.DataFrame, on, keep) -> tuple[list, list]:
    on = list(df.columns) if on is None else _cols(df, on)
    if keep is None:
        keep = [c for c in df.columns if c not in on] or list(df.columns)
    return on, _cols(df, keep)


def _kmeans_fit(df, k: int, on=None, keep=None, iters: int = 25, seed: int = 0):
    df = _df(df)
    on, _ = _on_keep(df, on, keep)
    df = df[on]
    X = _numeric_matrix(df)
    if not 2 <= k <= min(32, len(X) // 10):
        raise ValueError(f"k must be in [2, {min(32, len(X) // 10)}]")
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        lab = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            if (lab == j).any():
                C[j] = X[lab == j].mean(0)
    # the fitted state: centroids in rank space, plus the reference columns for ranks
    ref = {str(c): np.sort(df[c].to_numpy(dtype=float)) if _is_numeric(df[c]) else None
           for c in df.columns}
    return {"_centroids": C.round(6).tolist(),
            "_ref": {c: (v[np.linspace(0, len(v) - 1, 101).astype(int)].tolist()
                         if v is not None else None) for c, v in ref.items()}}


def _cluster(df, k: int, on=None, keep=None, _centroids=None, _ref=None, iters: int = 25,
             seed: int = 0):
    """Assign rows to the nearest fitted centroid using columns `on` (rank space, frozen
    quantile reference), sort rows by cluster label, keep columns `keep` (default: the
    columns not in `on`, or all columns if `on` is not given)."""
    df = _df(df)
    if _centroids is None:
        raise ValueError("cluster must be fitted first")
    on, keep = _on_keep(df, on, keep)
    full = df
    df = df[on]
    cols = []
    for c in df.columns:
        s = df[c]
        q = (_ref or {}).get(str(c))
        if q is not None and _is_numeric(s):
            v = np.interp(s.to_numpy(dtype=float), q, np.linspace(0, 1, len(q)))
        else:
            v = pd.Series(_symbols(s, 255)).rank(pct=True).to_numpy(dtype=float)
        cols.append(np.nan_to_num(v, nan=0.5))
    X = np.column_stack(cols)
    C = np.asarray(_centroids)
    lab = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
    return full.iloc[np.argsort(lab, kind="stable")][keep]


TRANSFORMS = {
    "identity": Transform("identity", _identity, "the table as given (current row order)"),
    "select": Transform("select", _select, "keep only the listed columns; params: cols"),
    "sort_by": Transform("sort_by", _sort_by,
                         "sort rows by columns `by` (earlier keys coarse-binned into `bins` "
                         "levels, the last by value), then keep `keep` (default: the rest); "
                         "params: by, keep, bins"),
    "cluster": Transform("cluster", _cluster,
                         "k-means on rank-transformed columns `on`, rows sorted by cluster, "
                         "columns `keep` kept (default: the others); fitted on the data it is "
                         "first run on; params: k, on, keep",
                         fit=_kmeans_fit),
}


# ---- nulls ---------------------------------------------------------------------------------

def _permute_all(df, rng):
    """Permute every column independently: breaks all links between columns and with row
    order; keeps every column's values."""
    df = _df(df)
    return pd.DataFrame({c: df[c].to_numpy()[rng.permutation(len(df))] for c in df.columns},
                        index=df.index)


def _permute_column(df, rng, col):
    """Permute one column: breaks its links with the other columns and with row order."""
    df = _df(df)
    _cols(df, [col])
    out = df.copy()
    out[col] = df[col].to_numpy()[rng.permutation(len(df))]
    return out


def _permute_columns(df, rng, cols):
    """Permute the rows of the listed columns together: breaks their links with the other
    columns, keeps the links among them and the other columns' row order."""
    df = _df(df)
    cols = _cols(df, cols)
    out = df.copy()
    idx = rng.permutation(len(df))
    for c in cols:
        out[c] = df[c].to_numpy()[idx]
    return out


def _permute_rows(df, rng):
    """Permute whole rows: keeps links between columns, breaks links with row order."""
    df = _df(df)
    return df.iloc[rng.permutation(len(df))]


NULLS = {
    "permute_all": NullModel("permute_all", _permute_all,
                             "permute each column independently: breaks every link between columns and every column's row order"),
    "permute_column": NullModel("permute_column", _permute_column,
                                "permute one column: tests that column's links; params: col"),
    "permute_columns": NullModel("permute_columns", _permute_columns,
                                 "permute the rows of columns `cols` together: tests their "
                                 "links with the other columns; params: cols"),
    "permute_rows": NullModel("permute_rows", _permute_rows,
                              "permute whole rows: tests structure along the row order"),
}


class TableAdapter(Adapter):
    def __init__(self, bins: int = 16):
        super().__init__("table", dict(TRANSFORMS), dict(NULLS), bins)

    def encode(self, out) -> np.ndarray:
        df = _df(out)
        if df.shape[1] == 0:
            raise ValueError("transform output has no columns")
        return np.concatenate([_symbols(df[c], self.bins) for c in df.columns])

    def split(self, data, heldout_frac, seed):
        df = _df(data)
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(df))
        k = int(round(len(df) * heldout_frac))
        ho = np.sort(idx[:k])
        ex = np.sort(idx[k:])
        return df.iloc[ex], df.iloc[ho], {"method": "random_rows"}

    def describe(self, data) -> dict:
        df = _df(data)
        cols = []
        for c in df.columns:
            s = df[c]
            d = {"name": str(c), "dtype": str(s.dtype), "n_missing": int(s.isna().sum()),
                 "n_unique": int(s.nunique())}
            if _is_numeric(s):
                d.update(min=float(s.min()), max=float(s.max()), mean=float(s.mean()))
            else:
                d["top"] = s.astype(str).value_counts().head(5).to_dict()
            cols.append(d)
        return {"shape": "table", "n_rows": int(len(df)), "n_cols": int(df.shape[1]),
                "columns": cols}

    def survey(self, data, n_min=None) -> list[tuple[TransformSpec, NullSpec]]:
        df = _df(data)
        cols = list(df.columns)
        battery = [(TransformSpec.of("identity"), NullSpec("permute_rows"))]
        for a in cols:  # does anything depend on a?
            battery.append((TransformSpec.of(("sort_by", {"by": [a]})),
                            NullSpec("permute_column", {"col": a})))
        if len(cols) <= MAX_PAIR_COLUMNS:
            # does b depend on a? The null permutes the key a, so b keeps its row order in
            # real and shuffled data alike (ties in a keep row order within the tie).
            for a, b in combinations(cols, 2):
                battery.append((TransformSpec.of(("sort_by", {"by": [a], "keep": [b]})),
                                NullSpec("permute_column", {"col": a})))
        n_short = min(len(df), n_min) if n_min else len(df)
        if len(cols) >= 2:  # grouping: clusters found in one half of the columns order the other
            half = [cols[0::2], cols[1::2]]
            for k in (2, 4):
                if n_short < 40 * k:
                    continue
                for on, keep in (half, half[::-1]):
                    battery.append((TransformSpec.of(("cluster", {"k": k, "on": on, "keep": keep})),
                                    NullSpec("permute_columns", {"cols": on})))
        return battery
