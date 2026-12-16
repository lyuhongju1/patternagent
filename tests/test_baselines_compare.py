"""WP2 comparison baselines: battery shape, claim mapping, screens on clear cases."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import baselines  # noqa: E402
import run_compare as rc  # noqa: E402
import table_criteria as tc  # noqa: E402


def test_exhaustive_battery_size_and_claims():
    data, truth, _ = rc.dataset("noise_mixed", 0.0, 6)
    bat = baselines.exhaustive_battery(data, 600)
    assert len(bat) == 1 + 6 + 6 + 60 + 120 + 70
    kinds = {tc.claim_of(t.to_dict(), n.to_dict())[0] for t, n in bat}
    assert kinds == {"row_order", "depends", "link", "grouping"}  # every test has a meaning


def test_screens_find_strong_link_and_nothing_on_noise():
    for kind in rc.KINDS:
        if kind in ("dcor", "hsic", "mi"):
            continue  # slow; covered by the smoke run
        r = rc.job(f"screen_{kind}", "linear", 0.3, 3)
        assert r["detected"] and not r["any_false"], kind
        r = rc.job(f"screen_{kind}", "noise_missing", 0.0, 6)
        assert not r["any_false"], kind


def test_screen_stats_small():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(300)
    df = pd.DataFrame({"a": x, "b": x ** 2 + 0.3 * rng.standard_normal(300),
                       "c": rng.choice(list("pqr"), 300)})
    for kind in ("dcor", "hsic", "mi"):
        assert baselines.screen_test(df, "a", "b", kind, 0, n=16)["z"] > 5, kind
        assert baselines.screen_test(df, "a", "c", kind, 0, n=16)["z"] < 4, kind


def test_score_claims_loose():
    truth = {"pairs": [["g1", "g2"]], "sets": [["g1", "g2"]], "row_order": False,
             "planted": ["g1", "g2", "g3"]}
    s = rc.score_claims("groups", truth, [("link", frozenset(["g1", "g2"]))])
    assert not s["detected"] and s["detected_loose"] and not s["any_false"]
