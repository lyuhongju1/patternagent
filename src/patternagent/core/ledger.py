"""Ledger of every test performed. The count sets the multiple-testing correction."""
from __future__ import annotations

import json
import time
from pathlib import Path


class Ledger:
    def __init__(self, path: str | Path | None = None):
        self.entries: list[dict] = []
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, entry: dict) -> None:
        entry = {"i": len(self.entries), "t": round(time.time(), 3), **entry}
        self.entries.append(entry)
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, sort_keys=True) + "\n")

    def count(self, stage: str | None = None) -> int:
        return sum(1 for e in self.entries if stage is None or e.get("stage") == stage)
