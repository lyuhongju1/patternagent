"""Transform and null specifications.

A transform is a chain of named steps with parameters. A null is one named shuffle with
parameters. Both have a canonical JSON form and a content hash, so a frozen spec can be
checked for changes between exploration and confirmation.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_default)


def _default(o: Any) -> Any:
    # numpy scalars and arrays (fitted state) serialize as plain lists / numbers
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"not JSON-serializable: {type(o).__name__}")


@dataclass(frozen=True)
class Step:
    name: str
    params: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"name": self.name, "params": json.loads(_canon(self.params))}


@dataclass(frozen=True)
class TransformSpec:
    steps: tuple[Step, ...]

    @classmethod
    def of(cls, *steps: tuple[str, dict] | str) -> "TransformSpec":
        out = []
        for s in steps:
            if isinstance(s, str):
                out.append(Step(s))
            else:
                out.append(Step(s[0], dict(s[1])))
        return cls(tuple(out))

    @classmethod
    def from_dict(cls, d: dict) -> "TransformSpec":
        return cls(tuple(Step(s["name"], dict(s.get("params", {}))) for s in d["steps"]))

    def to_dict(self) -> dict:
        return {"steps": [s.to_dict() for s in self.steps]}

    def label(self) -> str:
        parts = []
        for s in self.steps:
            p = ",".join(f"{k}={v}" for k, v in sorted(s.params.items()) if not k.startswith("_"))
            parts.append(f"{s.name}({p})" if p else s.name)
        return " > ".join(parts)

    def hash(self) -> str:
        return hashlib.sha256(_canon(self.to_dict()).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class NullSpec:
    name: str
    params: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "NullSpec":
        return cls(d["name"], dict(d.get("params", {})))

    def to_dict(self) -> dict:
        return {"name": self.name, "params": json.loads(_canon(self.params))}

    def label(self) -> str:
        p = ",".join(f"{k}={v}" for k, v in sorted(self.params.items()))
        return f"{self.name}({p})" if p else self.name

    def hash(self) -> str:
        return hashlib.sha256(_canon(self.to_dict()).encode()).hexdigest()[:16]


def data_hash(arr: Any) -> str:
    """Content hash of an array or DataFrame (values and shape, not memory layout)."""
    import numpy as np

    if hasattr(arr, "to_numpy") and hasattr(arr, "columns"):  # DataFrame
        h = hashlib.sha256()
        h.update(_canon([str(c) for c in arr.columns]).encode())
        for c in arr.columns:
            col = arr[c]
            h.update(str(col.dtype).encode())
            v = col.to_numpy()
            if v.dtype.kind == "O":  # text or mixed: hash the characters, never object pointers
                v = col.astype(str).to_numpy().astype("U")
            h.update(np.ascontiguousarray(v).tobytes())
        return h.hexdigest()[:16]
    a = np.ascontiguousarray(np.asarray(arr))
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()[:16]
