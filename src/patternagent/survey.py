"""Fixed survey: the adapter's battery on the exploration part, Bonferroni over the battery,
then confirmation of the survivors on the held-out part. No model involved."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .core.confirm import Confirmation, confirm
from .core.ledger import Ledger
from .core.null import TestResult, evaluate, p_value
from .core.score import DEFAULT_COMPRESSOR
from .core.split import SplitLock, make_split


@dataclass
class SurveyOutcome:
    lock: SplitLock
    results: list[TestResult]
    threshold: float
    candidates: list[TestResult]
    confirmations: list[Confirmation]

    @property
    def confirmed(self) -> list[Confirmation]:
        return [c for c in self.confirmations if c.confirmed]

    def summary(self) -> dict:
        return {
            "n_tests": len(self.results), "threshold": self.threshold,
            "n_candidates": len(self.candidates), "n_confirmed": len(self.confirmed),
            "confirmed": [{"transform": c.candidate.transform, "null": c.candidate.null,
                           "label": f"{c.candidate.transform_label} | {c.candidate.null_label}",
                           "explore_z": c.candidate.z, "explore_p": p_value(c.candidate),
                           "heldout_z": c.heldout.z, "heldout_p": p_value(c.heldout),
                           "heldout_bits_saved": c.heldout.bits_saved,
                           "coder": c.candidate.coder}
                          for c in self.confirmed],
            "candidates_failed": [f"{c.candidate.transform_label} | {c.candidate.null_label}"
                                  for c in self.confirmations if not c.confirmed],
        }


def run_survey(adapter, data, *, heldout_frac: float = 0.3, alpha: float = 0.01,
               n: int = 64, seed: int = 0, compressor: str = DEFAULT_COMPRESSOR,
               run_dir: str | Path | None = None, battery_fn=None,
               early_stop: bool = False, exact_confirm: bool = False) -> SurveyOutcome:
    """battery_fn(explore, n_min) replaces the adapter's battery (used by the baselines).
    early_stop: skip the remaining shuffles of a test that can no longer pass (same
    decisions, see `evaluate`)."""
    explore, heldout, lock = make_split(adapter, data, heldout_frac, seed)
    ledger = Ledger(Path(run_dir) / "ledger.jsonl" if run_dir else None)
    if run_dir:
        lock.save(Path(run_dir) / "split_lock.json")
    battery = (battery_fn or adapter.survey)(explore, n_min=len(heldout))
    results = [evaluate(adapter, t, nl, explore, n=n, seed=seed, compressor=compressor,
                        ledger=ledger, stage="survey", stop_below=alpha if early_stop else None)
               for t, nl in battery]
    thr = alpha / len(results)
    cands = [r for r in results if r.bits_saved > 0 and p_value(r) < thr]
    confs = confirm(adapter, cands, heldout, lock, alpha=alpha, n=n, seed=seed + 1,
                    ledger=ledger, early_stop=early_stop, exact=exact_confirm)
    out = SurveyOutcome(lock, results, thr, cands, confs)
    if run_dir:
        (Path(run_dir) / "survey.json").write_text(json.dumps(out.summary(), indent=2),
                                                    encoding="utf-8")
    return out
