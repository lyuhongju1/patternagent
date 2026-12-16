"""The "standard statistics" comparator: every column pair tested once on the full table with
the usual test for its types, Bonferroni over all pairs. No holdout, no search, no model.

  numeric with numeric      Spearman rank correlation
  text with numeric         Kruskal-Wallis (numeric values grouped by label)
  text with text            chi-square test of independence

Rows with a missing value in either column are dropped for that pair. A pair is claimed when
its p-value is below alpha / (number of pairs tested). Claims are returned as dependence
specs (x = [a], y = b) so bench/real_data.sides() scores them like any other test."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats


def _numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def pair_p(a: pd.Series, b: pd.Series) -> float:
    ok = a.notna() & b.notna()
    a, b = a[ok], b[ok]
    if len(a) < 5 or a.nunique() < 2 or b.nunique() < 2:
        return 1.0
    na, nb = _numeric(a), _numeric(b)
    if na and nb:
        p = stats.spearmanr(a, b).pvalue
    elif na or nb:
        num, lab = (a, b) if na else (b, a)
        groups = [num[lab == v].to_numpy() for v in lab.unique()]
        groups = [g for g in groups if len(g) > 0]
        if len(groups) < 2 or np.ptp(num.to_numpy()) == 0:
            return 1.0
        p = stats.kruskal(*groups).pvalue
    else:
        p = stats.chi2_contingency(pd.crosstab(a.astype(str), b.astype(str))).pvalue
    return float(p) if np.isfinite(p) else 1.0


def standard_bonf(df: pd.DataFrame, alpha: float = 0.01) -> dict:
    pairs = list(combinations(df.columns, 2))
    thr = alpha / len(pairs)
    tested = [(a, b, pair_p(df[a], df[b])) for a, b in pairs]
    claims = [{"type": "dependence", "kind": "standard", "x": [a], "y": b, "p": p}
              for a, b, p in tested if p < thr]
    return {"m": len(pairs), "threshold": thr, "confirmed_specs": claims}
