"""Exploration / held-out split, made once and locked by content hash."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .spec import data_hash


@dataclass
class SplitLock:
    shape: str
    method: str
    heldout_frac: float
    seed: int
    data_hash: str
    explore_hash: str
    heldout_hash: str
    n_explore: int
    n_heldout: int
    created: float

    def save(self, path: str | Path) -> None:
        p = Path(path)
        if p.exists():
            raise FileExistsError(f"split lock already exists at {p}; a split is made once")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SplitLock":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def verify_heldout(self, heldout) -> None:
        h = data_hash(heldout)
        if h != self.heldout_hash:
            raise ValueError(f"held-out data hash {h} does not match the lock {self.heldout_hash}")


def make_split(adapter, data, heldout_frac: float = 0.3, seed: int = 0):
    if not 0.05 <= heldout_frac <= 0.7:
        raise ValueError("heldout_frac must be in [0.05, 0.7]")
    explore, heldout, info = adapter.split(data, heldout_frac, seed)
    lock = SplitLock(shape=adapter.shape, method=info["method"], heldout_frac=heldout_frac,
                     seed=seed, data_hash=data_hash(data), explore_hash=data_hash(explore),
                     heldout_hash=data_hash(heldout), n_explore=len(explore),
                     n_heldout=len(heldout), created=round(time.time(), 3))
    return explore, heldout, lock
