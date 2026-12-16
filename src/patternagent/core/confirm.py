"""Re-test frozen candidates on the held-out part. No refitting, no tuning."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .ledger import Ledger
from .null import TestResult, evaluate, evaluate_exact, p_value
from .score import coders_for
from .spec import NullSpec, TransformSpec
from .split import SplitLock


@dataclass
class Confirmation:
    candidate: TestResult
    heldout: TestResult
    alpha: float
    threshold: float
    confirmed: bool


def confirm(adapter, candidates: list[TestResult], heldout, lock: SplitLock, *,
            alpha: float = 0.01, n: int = 64, seed: int = 0, ledger: Ledger | None = None,
            early_stop: bool = False, exact: bool = False, exact_mult: int = 2,
            exact_min: int = 500, freeze_coder: bool = False) -> list[Confirmation]:
    """Each candidate's fitted transform is applied unchanged to the held-out part.

    Bonferroni over the number of candidates sent to confirmation. A candidate is confirmed
    if its held-out p-value (`p_value`) is below the threshold and bits are saved.
    """
    lock.verify_heldout(heldout)
    if not candidates:
        return []
    thr = alpha / len(candidates)
    # exact=True: finite-sample valid p (see `evaluate_exact`), Bonferroni over the C coders
    # tried (freeze_coder=True keeps only the coder chosen on exploration, C = 1; it lost a
    # strong pattern in testing when the held-out effect showed under the other coder).
    # B shuffles with (B + 1) >= exact_mult * C * k / alpha, so p can reach thr with up to
    # exact_mult - 1 shuffles scoring at least as well as the real data.
    def coders_of(c):
        return (c.coder,) if freeze_coder else coders_for(c.compressor)
    C = max((len(coders_of(c)) for c in candidates), default=1)
    B = max(exact_min, math.ceil(exact_mult * C * len(candidates) / alpha))
    out = []
    for c in candidates:
        tspec = TransformSpec.from_dict(c.transform)
        if tspec.hash() != c.transform_hash:
            raise RuntimeError(f"candidate spec changed after selection: {c.transform_label}")
        if exact:
            h = evaluate_exact(adapter, tspec, NullSpec.from_dict(c.null), heldout,
                               coders=coders_of(c), n=B, threshold=thr, seed=seed,
                               compressor=c.compressor, ledger=ledger)
            ok = h.bits_saved > 0 and p_value(h) <= thr
        else:
            h = evaluate(adapter, tspec, NullSpec.from_dict(c.null), heldout, n=n, seed=seed,
                         compressor=c.compressor, refit=False, ledger=ledger, stage="confirm",
                         stop_below=alpha if early_stop else None)
            ok = h.bits_saved > 0 and p_value(h) < thr
        out.append(Confirmation(c, h, alpha, thr, bool(ok)))
    return out
