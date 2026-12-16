"""Wide-table pieces: generator, dependence tests, claim mapping, nomination rule."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import wide_criteria as wc  # noqa: E402
import wide_plants as wp  # noqa: E402

from patternagent.adapters.table import TableAdapter
from patternagent.agent.wide import top_k_rule
from patternagent.core.dependence import (ROW, DepSpec, evaluate_dep, evaluate_dep_exact,
                                          exact_n)


def test_generator_shape_and_truth():
    df, tr = wp.xor(1.0, np.random.default_rng(1), n=500)
    assert df.shape == (500, 40) and list(df.columns) == sorted(df.columns)
    assert len(tr["background"]) == 4 and len(tr["planted"]) == 3
    assert tr["sets"][-1] == tr["planted"]
    flat = {c for p in tr["background"] for c in p}
    assert not flat & set(tr["planted"])  # plant never reuses a background column


def test_depspec_validation():
    with pytest.raises(ValueError):
        DepSpec.of("dcor", ["a", "b", "c", "d"], "e")
    with pytest.raises(ValueError):
        DepSpec.of("dcor", [ROW, "a"], "b")
    with pytest.raises(ValueError):
        DepSpec.of("dcor", ["a"], "a")
    with pytest.raises(ValueError):
        DepSpec.of("mic", ["a"], "b")
    assert DepSpec.of("dcor", ["b", "a"], "c") == DepSpec.of("dcor", ["a", "b"], "c")


def test_joint_dcor_sees_xor_that_pairs_miss():
    df, tr = wp.xor(1.2, np.random.default_rng(5), n=1400)
    a, b, c = tr["planted"]
    joint = evaluate_dep(DepSpec.of("dcor", [a, b], c), df)
    assert joint.z > 8
    assert evaluate_dep(DepSpec.of("dcor", [a], c), df).z < 3


def test_exact_dep_p_is_calibrated_on_noise():
    df, _ = wp.noise_mixed(0.0, np.random.default_rng(3), n=300)
    cols = [c for c in df.columns][:20]
    ps = [evaluate_dep_exact(DepSpec.of("linear", [cols[i]], cols[i + 1]), df, n=99,
                             threshold=1.0, seed=i).p for i in range(0, 19)]
    assert min(ps) >= 1 / 100
    assert np.mean(np.array(ps) <= 0.2) <= 0.45  # loose: 19 tests, some background pairs
    assert exact_n(10, 0.01) == 2000 and exact_n(1, 0.01) == 500


def test_claim_mapping_for_dependence_specs():
    _, tr = wp.groups(1.0, np.random.default_rng(2), n=300)
    a, b, c = tr["planted"]
    dep = lambda x, y: {"type": "dependence", "kind": "dcor", "x": x, "y": y}
    s = wc.score_dataset("groups", tr, [dep([a, b], c)])
    assert s["detected"] and not s["any_false"]
    s = wc.score_dataset("groups", tr, [dep([a], b)])
    assert not s["detected"] and s["detected_loose"]
    bg = tr["background"][0]
    s = wc.score_dataset("noise_mixed", tr, [dep([bg[0]], bg[1])])
    assert not s["any_false"]  # background links are true structure
    s = wc.score_dataset("groups", tr, [dep([ROW], a)])
    assert s["any_false"] and s["false_claims"] == ["row_order"]


def test_top_k_rule_orders_by_p_and_skips_negative_effects():
    from types import SimpleNamespace as NS
    from patternagent.core.dependence import DepResult
    mk = lambda p, z, ex: DepResult({}, "", "", 0, 0, ex, z, p, 64)
    res = {"D1": mk(0.01, 2, 0.1), "D2": mk(1e-5, 4, 0.1), "D3": mk(1e-9, 6, -0.1),
           "D4": mk(1e-5, 5, 0.1)}
    assert top_k_rule(res, 2) == ["D4", "D2"]
