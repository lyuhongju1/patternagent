"""Exact (finite-sample valid) held-out confirmation."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import run_compare as rc  # noqa: E402

from patternagent.adapters.table import TableAdapter  # noqa: E402
from patternagent.core.confirm import confirm  # noqa: E402
from patternagent.core.null import evaluate, evaluate_exact, p_value  # noqa: E402
from patternagent.core.spec import NullSpec, TransformSpec  # noqa: E402
from patternagent.core.split import make_split  # noqa: E402
from patternagent.survey import run_survey  # noqa: E402


def test_strong_link_confirms_exactly():
    data, truth, _ = rc.dataset("linear", 0.3, 0)
    out = run_survey(TableAdapter(), data, exact_confirm=True)
    assert out.confirmed, "a strong planted link should pass exact confirmation"
    for c in out.confirmations:
        h = c.heldout
        assert h.exact and set(h.per_coder) == {"markov", "local"}
        assert p_value(h) == h.p_emp >= 2 / (h.per_coder[h.coder]["n_planned"] + 1)


def test_survey_with_exact_confirmation_is_quiet_on_noise():
    for plant, rep in (("noise_mixed", 40), ("noise_missing", 41), ("noise_lumpy", 42)):
        data, _, _ = rc.dataset(plant, 0.0, rep)  # outside the evaluation sets
        assert not run_survey(TableAdapter(), data, exact_confirm=True).confirmed, plant


def test_exact_p_is_calibrated_on_noise():
    """Under no pattern the exact p is (super-)uniform. Forcing every survey test through
    confirmation (no exploration filter) on noise, about 10 % of p-values fall at or below
    0.1; the bound allows for chance (binomial, n about 105)."""
    ad = TableAdapter()
    ps = []
    for rep in range(40, 55):
        data, _, _ = rc.dataset("noise_mixed", 0.0, rep)
        ex, ho, _ = make_split(ad, data, 0.3, 0)
        for t, n in ad.survey(ex, n_min=len(ho))[1:22:3]:
            r = evaluate(ad, t, n, ex, n=8)
            h = evaluate_exact(ad, TransformSpec.from_dict(r.transform), n, ho, coders=(r.coder,),
                               n=49, threshold=1.0, seed=rep)
            ps.append(h.p_emp)
    ps = np.array(ps)
    assert (ps <= 0.1).mean() < 0.2 and (ps <= 0.5).mean() < 0.65


def test_strong_pattern_survives_when_coders_disagree():
    """nonmono 0.8 rep 7: exploration picks the 'local' coder, the held-out effect shows under
    'markov'. Freezing the coder loses it; Bonferroni over both coders keeps it."""
    data, _, _ = rc.dataset("nonmono", 0.8, 7)
    assert run_survey(TableAdapter(), data, exact_confirm=True).confirmed


def test_early_stop_never_changes_the_decision():
    ad = TableAdapter()
    data, _, _ = rc.dataset("nonmono", 0.3, 0)
    ex, ho, lock = make_split(ad, data, 0.3, 0)
    t, n = TransformSpec.of(("sort_by", {"by": ["g1"], "keep": ["g3"]})), NullSpec("permute_column", {"col": "g1"})
    fitted = TransformSpec.from_dict(evaluate(ad, t, n, ex, n=8).transform)
    for thr in (0.002, 0.01, 0.05, 0.2):
        fast = evaluate_exact(ad, fitted, n, ho, coders=("markov",), n=199, threshold=thr)
        full = evaluate_exact(ad, fitted, n, ho, coders=("markov",), n=199, threshold=1.0)
        assert (fast.p_emp <= thr) == (full.p_emp <= thr)
        assert fast.p_emp <= full.p_emp or fast.p_emp > thr


def test_data_hash_is_content_based_for_text_columns():
    """Text columns used to hash object pointers (pandas 3 'str' dtype), so the hash, and the
    shuffle seeds built from it, changed between processes. Same content, new objects: same hash."""
    import pandas as pd
    from patternagent.core.spec import data_hash
    a = pd.DataFrame({"x": [1.0, 2.0, 3.0], "c": ["pq", "rs", "pq"]})
    b = pd.DataFrame({"x": [1.0, 2.0, 3.0], "c": ["".join(["p", "q"]), "".join(["r", "s"]), "".join(["p", "q"])]})
    o = a.astype({"c": object})
    assert data_hash(a) == data_hash(b)
    assert data_hash(o) == data_hash(o.copy(deep=True))
    assert data_hash(a) != data_hash(pd.DataFrame({"x": [1.0, 2.0, 3.0], "c": ["pq", "rs", "rs"]}))
