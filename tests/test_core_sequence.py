import numpy as np
import pytest

from patternagent.adapters.sequence import SequenceAdapter, fold_periods
from patternagent.core.confirm import confirm
from patternagent.core.ledger import Ledger
from patternagent.core.null import evaluate, p_value
from patternagent.core.score import code_bits, kt_bits
from patternagent.core.serialize import symbolize
from patternagent.core.spec import NullSpec, TransformSpec
from patternagent.core.split import SplitLock, make_split

A = SequenceAdapter()


def periodic(n=3000, P=23, amp=1.0, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return amp * np.sin(2 * np.pi * t / P) + rng.standard_normal(n)


def noise(n=3000, seed=2):
    return np.random.default_rng(seed).standard_normal(n)


def test_kt_matches_uniform_for_iid():
    s = np.random.default_rng(0).integers(0, 16, 20000)
    bits = kt_bits(s, 0, 16)
    assert abs(bits / len(s) - 4.0) < 0.01


def test_symbolize_equal_frequency_and_nan():
    x = np.arange(160, dtype=float)
    x[5] = np.nan
    s = symbolize(x, 16)
    assert s[5] == 16
    counts = np.bincount(s[s < 16], minlength=16)
    assert counts.min() >= 9 and counts.max() <= 10


@pytest.mark.parametrize("comp", ["best", "markov", "local", "zlib"])
def test_periodic_beats_shuffles_noise_does_not(comp):
    t = TransformSpec.of(("fold", {"period": 23}))
    nl = NullSpec("cycle_rotate", {"period": 23})
    r = evaluate(A, t, nl, periodic(), n=32, compressor=comp)
    assert r.bits_saved > 0 and p_value(r) < 1e-4
    r0 = evaluate(A, t, nl, noise(), n=32, compressor=comp)
    assert p_value(r0) > 1e-3


def test_identity_vs_permute_detects_ar1_not_noise():
    rng = np.random.default_rng(3)
    x = np.zeros(3000)
    for i in range(1, 3000):
        x[i] = 0.8 * x[i - 1] + rng.standard_normal()
    t, nl = TransformSpec.of("identity"), NullSpec("permute")
    assert p_value(evaluate(A, t, nl, x, n=32)) < 1e-4
    assert p_value(evaluate(A, t, nl, noise(), n=32)) > 1e-3


def test_aaft_keeps_values():
    x = noise(1001)
    y = A.nulls["aaft"].draw(x, np.random.default_rng(0))
    assert np.array_equal(np.sort(x), np.sort(y))


def test_cycle_rotate_keeps_row_multisets():
    x = periodic(230, P=23)
    y = A.nulls["cycle_rotate"].draw(x, np.random.default_rng(0), period=23)
    assert np.allclose(np.sort(x.reshape(10, 23), 1), np.sort(y.reshape(10, 23), 1))


def test_reproducible_and_ledger():
    led = Ledger()
    t, nl = TransformSpec.of("identity"), NullSpec("permute")
    a = evaluate(A, t, nl, noise(), n=16, seed=5, ledger=led)
    b = evaluate(A, t, nl, noise(), n=16, seed=5, ledger=led)
    assert a.null_mean == b.null_mean and led.count() == 2


def test_unknown_names_fail_loudly():
    with pytest.raises(ValueError, match="unknown sequence transform"):
        evaluate(A, TransformSpec.of("nope"), NullSpec("permute"), noise(), n=16)
    with pytest.raises(ValueError, match="unknown sequence null"):
        evaluate(A, TransformSpec.of("identity"), NullSpec("nope"), noise(), n=16)


def test_split_lock_and_confirm(tmp_path):
    x = periodic(4000)
    ex, ho, lock = make_split(A, x, 0.3)
    assert len(ex) == 2800 and lock.method == "contiguous_tail"
    lock.save(tmp_path / "split.json")
    with pytest.raises(FileExistsError):
        lock.save(tmp_path / "split.json")
    lock = SplitLock.load(tmp_path / "split.json")
    c = evaluate(A, TransformSpec.of(("fold", {"period": 23})),
                 NullSpec("cycle_rotate", {"period": 23}), ex, n=32)
    res = confirm(A, [c], ho, lock, n=32)
    assert res[0].confirmed
    with pytest.raises(ValueError, match="does not match"):
        confirm(A, [c], ho[:-1], lock, n=32)


def test_fold_periods_range():
    ps = fold_periods(4000)
    assert ps[0] == 2 and 64 in ps and max(ps) <= 500 and ps == sorted(set(ps))


def test_best_composite_pays_for_the_choice():
    r = evaluate(A, TransformSpec.of("identity"), NullSpec("permute"), noise(), n=32)
    assert set(r.per_coder) == {"markov", "local"}
    win = r.per_coder[r.coder]
    assert p_value(r) == min(1.0, 2 * win["p"])
