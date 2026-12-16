"""Append-only JSONL trace of everything the agent run did: API calls, model output, tool
inputs and outputs, phase boundaries. A run is judged from this file, not from what the
model says about itself."""
from __future__ import annotations

import json
import time
from pathlib import Path


def _plain(o):
    if hasattr(o, "model_dump"):
        return o.model_dump(mode="json", exclude_none=True)
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if hasattr(o, "__dict__"):
        return {k: v for k, v in vars(o).items() if not k.startswith("_")}
    return str(o)


class Trace:
    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self.events: list[dict] = []
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, kind: str, **fields) -> None:
        ev = {"i": len(self.events), "t": round(time.time(), 3), "kind": kind, **fields}
        ev = json.loads(json.dumps(ev, default=_plain))
        self.events.append(ev)
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(ev, sort_keys=True) + "\n")
