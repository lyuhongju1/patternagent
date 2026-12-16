"""Unlogged views (necessity study): built from the exploration rows only, never logged."""
import numpy as np
import pandas as pd

from patternagent.adapters.table import TableAdapter
from patternagent.agent import views
from patternagent.core.split import make_split


def _table(seed=0, n=400):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=n), rng.normal(size=n)
    return pd.DataFrame({"a": a, "b": b, "y": a * b + 0.1 * rng.normal(size=n),
                         "c": rng.choice(list("xyz"), n), "d": rng.normal(size=n)})


def test_views_ignore_heldout_rows():
    df = _table()
    explore, heldout, _ = make_split(TableAdapter(), df, 0.3, 0)
    changed = df.copy()
    changed.loc[heldout.index, "y"] = 1e6  # tamper with held-out rows only
    explore2, heldout2, _ = make_split(TableAdapter(), changed, 0.3, 0)
    assert list(explore.index) == list(explore2.index)
    for kind in ("pairs", "triples"):
        assert views.profile(explore, kind) == views.profile(explore2, kind)


def test_triples_find_interaction():
    top = views.triples(_table(n=600))[0]
    assert top["y"] == "y" and {top["a"], top["b"]} == {"a", "b"}


def test_view_not_in_ledger(tmp_path):
    from patternagent.agent import wide
    from patternagent.agent.wide import WideConfig
    import inspect
    src = inspect.getsource(wide._view_text)
    assert "ledger" not in src.split('"""')[-1]


def test_dtriples_matches_the_dcor_test_and_finds_a_joint_effect():
    import numpy as np
    import pandas as pd
    from patternagent.agent.views import _dcor_sq, _sqdist, dtriples
    from patternagent.core.dependence import DepSpec, _Prepared
    rng = np.random.default_rng(3)
    n = 300
    df = pd.DataFrame({f"c{i}": rng.normal(size=n) for i in range(6)})
    df["c0"] = np.sign(df.c1) * np.sign(df.c2) + 0.3 * rng.normal(size=n)
    df["cat"] = rng.choice(list("abcd"), n)
    D, _ = _sqdist(df)
    assert abs(_dcor_sq(D["c1"] + D["cat"], D["c0"])
               - _Prepared(DepSpec.of("dcor", ["c1", "cat"], "c0"), df).stat()) < 1e-5
    top = dtriples(df, top=3)
    assert {frozenset((t["y"], t["a"], t["b"])) for t in top} == {frozenset(("c0", "c1", "c2"))}
