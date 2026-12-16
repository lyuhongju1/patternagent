import numpy as np
import pandas as pd
import pytest

from patternagent.adapters.table import TableAdapter
from patternagent.core.confirm import confirm
from patternagent.core.null import evaluate, p_value
from patternagent.core.spec import NullSpec, TransformSpec
from patternagent.core.split import make_split

A = TableAdapter()


def table(n=2000, r=0.0, seed=0):
    g = np.random.default_rng(seed)
    a = g.standard_normal(n)
    return pd.DataFrame({
        "a": a,
        "b": r * a + np.sqrt(1 - r * r) * g.standard_normal(n),
        "c": g.choice(["x", "y", "z"], n),
        "d": g.integers(0, 4, n),
    })


def pair(a, b):
    return (TransformSpec.of(("sort_by", {"by": [a], "keep": [b]})),
            NullSpec("permute_column", {"col": b}))


def test_pair_dependence_detected_and_not_in_noise():
    t, nl = pair("a", "b")
    assert p_value(evaluate(A, t, nl, table(r=0.5), n=32)) < 1e-4
    assert p_value(evaluate(A, t, nl, table(r=0.0), n=32)) > 1e-3


def test_categorical_dependence():
    df = table()
    g = np.random.default_rng(1)
    df["c"] = np.where(df["a"] + 0.8 * g.standard_normal(len(df)) > 0, "hi", "lo")
    t, nl = pair("a", "c")
    assert p_value(evaluate(A, t, nl, df, n=32)) < 1e-4


def test_xor_needs_two_keys():
    g = np.random.default_rng(2)
    n = 3000
    a, b = g.standard_normal(n), g.standard_normal(n)
    c = np.sign(a) * np.sign(b) + 0.7 * g.standard_normal(n)
    df = pd.DataFrame({"a": a, "b": b, "c": c})
    assert p_value(evaluate(A, *pair("a", "c"), df, n=32)) > 1e-3
    t = TransformSpec.of(("sort_by", {"by": ["a", "b"], "keep": ["c"], "bins": 2}))
    assert p_value(evaluate(A, t, NullSpec("permute_column", {"col": "c"}), df, n=32)) < 1e-4


def test_cluster_fit_frozen_and_confirmed():
    g = np.random.default_rng(3)
    n = 2000
    grp = g.integers(0, 3, n)
    shift = np.array([[1.0, -1.0, 1.0, -1.0], [-1.0, 0.0, 0.0, 1.0], [0.0, 1.0, -1.0, 0.0]])
    df = pd.DataFrame({f"v{j}": shift[grp, j] + g.standard_normal(n) for j in range(4)})
    ex, ho, lock = make_split(A, df, 0.3)
    spec = ("cluster", {"k": 3, "on": ["v0", "v1"], "keep": ["v2", "v3"]})
    c = evaluate(A, TransformSpec.of(spec), NullSpec("permute_all"), ex, n=32)
    assert "_centroids" in c.transform["steps"][0]["params"]
    assert p_value(c) < 1e-4
    res = confirm(A, [c], ho, lock, n=32)
    assert res[0].confirmed


def test_unfitted_cluster_fails_loudly():
    with pytest.raises(ValueError, match="not fitted"):
        A.run(TransformSpec.of(("cluster", {"k": 2})), table(), refit=False)


def test_row_order_trend():
    df = table()
    df["a"] = np.linspace(0, 3, len(df)) + np.random.default_rng(4).standard_normal(len(df))
    r = evaluate(A, TransformSpec.of("identity"), NullSpec("permute_rows"), df, n=32)
    assert p_value(r) < 1e-4


def test_split_random_rows_keeps_order():
    ex, ho, lock = make_split(A, table(1000), 0.3)
    assert len(ho) == 300 and lock.method == "random_rows"
    assert ex.index.is_monotonic_increasing and ho.index.is_monotonic_increasing


def test_survey_battery_valid():
    df = table()
    bat = A.survey(df, n_min=600)
    assert len(bat) == 1 + 4 + 6 + 4
    assert all(nl.name != "permute_all" for _, nl in bat)
    for t, nl in bat:
        A.check(t, nl)


def test_unknown_column_fails_loudly():
    with pytest.raises(ValueError, match="unknown columns"):
        A.run(TransformSpec.of(("sort_by", {"by": ["zz"]})), table(), refit=True)


def test_row_drift_is_not_a_link():
    """Regression (table_run1): a trend along the rows in one column must not appear as a
    link or a grouping, even with a tied (categorical) sort key."""
    g = np.random.default_rng(5)
    n = 2000
    df = pd.DataFrame({"a": g.standard_normal(n), "c": g.choice(list("pqrs"), n),
                       "b": 2.0 * (np.linspace(0, 1, n) - 0.5) + g.standard_normal(n)})
    for t, nl in A.survey(df, n_min=600):
        if t.steps[0].name == "identity":
            continue
        assert p_value(evaluate(A, t, nl, df, n=32)) > 1e-3, (t.label(), nl.label())
