"""Score a transform on real data against the same transform on shuffled data."""
from __future__ import annotations

import zlib
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.stats import norm

from .ledger import Ledger
from .score import DEFAULT_COMPRESSOR, code_bits, coders_for
from .spec import NullSpec, TransformSpec, data_hash


@dataclass
class TestResult:
    """Headline fields describe the winning coder; `per_coder` has every coder's numbers.
    With more than one coder, `p_value` applies a Bonferroni factor for the choice."""
    transform: dict          # fitted transform spec (frozen form)
    transform_label: str
    transform_hash: str      # hash of the fitted spec
    null: dict
    null_label: str
    data_hash: str
    compressor: str          # as requested ("best" or a single coder)
    coder: str               # the coder the headline numbers come from
    n_null: int
    seed: int
    real_bits: float
    null_mean: float
    null_sd: float
    null_min: float
    bits_saved: float        # null_mean - real_bits (positive = structure)
    z: float
    p_emp: float             # (1 + #null <= real) / (n + 1)
    p_gauss: float           # one-sided normal tail; usable below 1/(n+1)
    per_coder: dict = field(default_factory=dict)
    stage: str = ""
    exact: bool = False      # Monte Carlo permutation p only (no Gaussian tail), one frozen coder

    def to_dict(self) -> dict:
        return asdict(self)


def _rng(seed: int, *keys: str) -> np.random.Generator:
    return np.random.default_rng([seed] + [zlib.crc32(k.encode()) for k in keys])


def _single_p(p_emp: float, p_gauss: float, n: int) -> float:
    """If the real score beats every shuffle, the empirical p is stuck at 1/(n+1) and the
    Gaussian tail resolves smaller values. Otherwise the larger of the two is used, so a
    light-tailed Gaussian fit cannot overstate significance."""
    return p_gauss if p_emp <= 1 / (n + 1) else max(p_emp, p_gauss)


def _stats(real: float, nulls: np.ndarray) -> dict:
    n = len(nulls)
    mu, sd = float(nulls.mean()), float(nulls.std(ddof=1))
    p_emp = (1 + int((nulls <= real).sum())) / (n + 1)
    if sd > 0:
        z = (mu - real) / sd
        p_gauss = float(norm.sf(z))
    else:  # degenerate null (every shuffle identical): only the empirical p is meaningful
        z = float("inf") if real < mu else 0.0
        p_gauss = p_emp
    return {"real_bits": real, "null_mean": mu, "null_sd": sd, "null_min": float(nulls.min()),
            "bits_saved": mu - real, "z": float(z), "p_emp": p_emp, "p_gauss": p_gauss,
            "p": _single_p(p_emp, p_gauss, n)}


def evaluate(adapter, tspec: TransformSpec, nspec: NullSpec, data, *, n: int = 64,
             seed: int = 0, compressor: str = DEFAULT_COMPRESSOR, refit: bool = True,
             ledger: Ledger | None = None, stage: str = "",
             stop_below: float | None = None) -> TestResult:
    """Real score vs. null distribution for one (transform, null) pair.

    refit=True (exploration): fittable steps are fit on the real data and refit on each
    shuffle, so the null sees the same pipeline. refit=False (confirmation): the spec must
    already carry fitted state, which is applied unchanged to real and shuffled data.

    stop_below (optional, used by the baselines): stop drawing shuffles once every coder has
    a shuffle scoring at least as well as the real data, provided the p-value can then no
    longer fall below stop_below (coders x 2/(n+1) >= stop_below). Any decision at a
    threshold <= stop_below is the same as with all n shuffles; n_null records the shuffles
    drawn.
    """
    adapter.check(tspec, nspec)
    if n < 8:
        raise ValueError("n (shuffles) must be at least 8")
    coders = coders_for(compressor)
    out, fitted = adapter.run(tspec, data, refit=refit)
    sym = adapter.encode(out)
    K = adapter.alphabet
    real = {c: code_bits(sym, c, K) for c in coders}
    null_model = adapter.nulls[nspec.name]
    rng = _rng(seed, tspec.hash(), nspec.hash(), data_hash(data))
    nulls = {c: np.empty(n) for c in coders}
    can_stop = stop_below is not None and len(coders) * 2 / (n + 1) >= stop_below
    beaten = {c: False for c in coders}
    drawn = n
    for i in range(n):
        shuf = null_model.draw(data, rng, **nspec.params)
        o, _ = adapter.run(tspec, shuf, refit=refit)
        so = adapter.encode(o)
        for c in coders:
            nulls[c][i] = code_bits(so, c, K)
            beaten[c] = beaten[c] or nulls[c][i] <= real[c]
        if can_stop and i >= 1 and all(beaten.values()):
            drawn = i + 1
            break
    nulls = {c: v[:drawn] for c, v in nulls.items()}
    n = drawn
    per = {c: _stats(real[c], nulls[c]) for c in coders}
    win = min(coders, key=lambda c: (per[c]["p"], -per[c]["z"]))
    w = per[win]
    res = TestResult(
        transform=fitted.to_dict(), transform_label=fitted.label(),
        transform_hash=fitted.hash(), null=nspec.to_dict(), null_label=nspec.label(),
        data_hash=data_hash(data), compressor=compressor, coder=win, n_null=n, seed=seed,
        real_bits=w["real_bits"], null_mean=w["null_mean"], null_sd=w["null_sd"],
        null_min=w["null_min"], bits_saved=w["bits_saved"], z=w["z"], p_emp=w["p_emp"],
        p_gauss=w["p_gauss"], per_coder=per, stage=stage)
    if ledger is not None:
        ledger.record({k: v for k, v in res.to_dict().items() if k != "transform"}
                      | {"transform": tspec.to_dict(), "p": p_value(res)})
    return res


def p_value(r: TestResult) -> float:
    """The p-value used for every decision: the winning coder's p (see `_single_p`) times
    the number of coders tried, capped at 1."""
    if r.exact:
        return r.p_emp
    k = max(1, len(r.per_coder))
    return min(1.0, k * _single_p(r.p_emp, r.p_gauss, r.n_null))


def evaluate_exact(adapter, tspec: TransformSpec, nspec: NullSpec, data, *, coders,
                   n: int, threshold: float, seed: int = 0, compressor: str = DEFAULT_COMPRESSOR,
                   ledger: Ledger | None = None, stage: str = "confirm") -> TestResult:
    """Held-out re-test with a finite-sample valid p-value and no Gaussian tail. For each
    coder c, p_c = (1 + #shuffles scoring at least as well) / (n + 1); the reported p is
    min(1, len(coders) * min_c p_c) (Bonferroni over coders; one coder = no factor). Under the
    null (data invariant under the shuffle) P(p <= t) <= t for every t. Shuffling stops once
    no coder can still reach the threshold; that decision cannot change, and the reported p
    is then a lower bound above the threshold."""
    coders = tuple(coders)
    adapter.check(tspec, nspec)
    out, fitted = adapter.run(tspec, data, refit=False)
    K = adapter.alphabet
    sym = adapter.encode(out)
    real = {c: code_bits(sym, c, K) for c in coders}
    null_model = adapter.nulls[nspec.name]
    rng = _rng(seed, tspec.hash(), nspec.hash(), data_hash(data), "exact")
    max_count = threshold * (n + 1) / len(coders) - 1  # coder c can pass iff count_c <= max_count
    vals = {c: [] for c in coders}
    count = {c: 0 for c in coders}
    for _ in range(n):
        o, _ = adapter.run(tspec, null_model.draw(data, rng, **nspec.params), refit=False)
        so = adapter.encode(o)
        for c in coders:
            v = code_bits(so, c, K)
            vals[c].append(v)
            count[c] += v <= real[c]
        if all(count[c] > max_count + 1e-12 for c in coders):
            break
    per = {}
    for c in coders:
        nl = np.array(vals[c])
        mu, sd = float(nl.mean()), (float(nl.std(ddof=1)) if len(nl) > 1 else 0.0)
        pc = (1 + count[c]) / (n + 1)
        per[c] = {"real_bits": real[c], "null_mean": mu, "null_sd": sd, "null_min": float(nl.min()),
                  "bits_saved": mu - real[c], "z": (mu - real[c]) / sd if sd > 0 else 0.0,
                  "p_emp": pc, "p_gauss": pc, "p": pc, "n_planned": n,
                  "stopped": len(nl) < n}
    win = min(coders, key=lambda c: (per[c]["p"], -per[c]["z"]))
    w = per[win]
    p = min(1.0, len(coders) * w["p"])
    res = TestResult(
        transform=fitted.to_dict(), transform_label=fitted.label(),
        transform_hash=fitted.hash(), null=nspec.to_dict(), null_label=nspec.label(),
        data_hash=data_hash(data), compressor=compressor, coder=win, n_null=len(vals[win]),
        seed=seed, real_bits=w["real_bits"], null_mean=w["null_mean"], null_sd=w["null_sd"],
        null_min=w["null_min"], bits_saved=w["bits_saved"], z=w["z"], p_emp=p, p_gauss=p,
        per_coder=per, stage=stage, exact=True)
    if ledger is not None:
        ledger.record({k: v for k, v in res.to_dict().items() if k != "transform"}
                      | {"transform": tspec.to_dict(), "p": p})
    return res
