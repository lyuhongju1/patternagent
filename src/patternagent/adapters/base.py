"""Adapter interface: what a transform, a null and a split mean for one data shape."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from ..core.serialize import DEFAULT_BINS
from ..core.spec import NullSpec, Step, TransformSpec


@dataclass(frozen=True)
class Transform:
    name: str
    apply: Callable[..., Any]
    doc: str
    # fit(data, **params) -> dict of fitted state. Keys must start with "_". A transform with
    # a fit step is refit on every shuffle during exploration and frozen for confirmation.
    fit: Callable[..., dict] | None = None


@dataclass(frozen=True)
class NullModel:
    name: str
    draw: Callable[..., Any]  # draw(data, rng, **params) -> shuffled data of the same kind
    doc: str


@dataclass
class Adapter:
    shape: str
    transforms: dict[str, Transform] = field(default_factory=dict)
    nulls: dict[str, NullModel] = field(default_factory=dict)
    bins: int = DEFAULT_BINS

    @property
    def alphabet(self) -> int:
        """Symbol alphabet size: `bins` value symbols plus one for missing values. Fixed per
        adapter, so real and shuffled streams are coded over the same alphabet."""
        return self.bins + 1

    # ---- shape-specific hooks -------------------------------------------------------------
    def encode(self, out: Any) -> np.ndarray:
        """Transform output -> uint8 symbol stream."""
        raise NotImplementedError

    def split(self, data: Any, heldout_frac: float, seed: int) -> tuple[Any, Any, dict]:
        raise NotImplementedError

    def survey(self, data: Any, n_min: int | None = None) -> list[tuple[TransformSpec, NullSpec]]:
        """Fixed battery for `data`. `n_min` is the length of the shortest part the battery
        will later be applied to (the held-out part); every entry must be valid on it."""
        raise NotImplementedError

    def describe(self, data: Any) -> dict:
        raise NotImplementedError

    # ---- generic --------------------------------------------------------------------------
    def check(self, tspec: TransformSpec, nspec: NullSpec | None = None) -> None:
        for s in tspec.steps:
            if s.name not in self.transforms:
                raise ValueError(f"unknown {self.shape} transform {s.name!r}; "
                                 f"available: {sorted(self.transforms)}")
        if nspec is not None and nspec.name not in self.nulls:
            raise ValueError(f"unknown {self.shape} null {nspec.name!r}; "
                             f"available: {sorted(self.nulls)}")

    def run(self, tspec: TransformSpec, data: Any, refit: bool) -> tuple[Any, TransformSpec]:
        """Apply a transform chain. Returns the output and the spec with fitted state filled in.

        refit=True fits every fittable step on `data`. refit=False requires the fitted state to
        be present already (frozen spec) and fails loudly otherwise.
        """
        self.check(tspec)
        cur = data
        fitted_steps = []
        for s in tspec.steps:
            t = self.transforms[s.name]
            params = dict(s.params)
            if t.fit is not None:
                has_state = any(k.startswith("_") for k in params)
                if refit:
                    params = {k: v for k, v in params.items() if not k.startswith("_")}
                    state = t.fit(cur, **params)
                    bad = [k for k in state if not k.startswith("_")]
                    if bad:
                        raise RuntimeError(f"fit state keys must start with '_': {bad}")
                    params.update(state)
                elif not has_state:
                    raise ValueError(f"step {s.name!r} is not fitted; a frozen spec needs its "
                                     "fitted state (run it once with refit=True on exploration)")
            cur = t.apply(cur, **params)
            fitted_steps.append(Step(s.name, params))
        return cur, TransformSpec(tuple(fitted_steps))
