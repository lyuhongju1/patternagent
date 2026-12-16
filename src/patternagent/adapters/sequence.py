"""Sequence adapter: one-dimensional ordered data (time series, numeric streams).

Neighbour means adjacent in index. Held-out part is the contiguous tail, since a random split
would destroy the order being tested.
"""
from __future__ import annotations

import numpy as np

from ..core.serialize import symbolize
from ..core.spec import NullSpec, TransformSpec
from .base import Adapter, NullModel, Transform


def _as_seq(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim != 1:
        raise ValueError(f"sequence data must be 1D, got shape {a.shape}")
    return a


# ---- transforms ----------------------------------------------------------------------------

def _identity(x):
    return _as_seq(x)


def _diff(x, lag: int = 1):
    x = _as_seq(x)
    if not 1 <= lag < len(x):
        raise ValueError(f"lag must be in [1, {len(x) - 1}]")
    return x[lag:] - x[:-lag]


def _block_mean(x, scale: int):
    x = _as_seq(x)
    m = len(x) // scale
    if scale < 2 or m < 8:
        raise ValueError(f"scale {scale} leaves {m} blocks; need scale >= 2 and >= 8 blocks")
    return x[: m * scale].reshape(m, scale).mean(axis=1)


def _fold(x, period: int):
    """Write the series in rows of length `period` and read it column by column, so values
    at the same phase become neighbours."""
    x = _as_seq(x)
    m = len(x) // period
    if period < 2 or m < 4:
        raise ValueError(f"period {period} leaves {m} cycles; need period >= 2 and >= 4 cycles")
    return x[: m * period].reshape(m, period).T.ravel()


def _abs(x):
    return np.abs(_as_seq(x))


TRANSFORMS = {
    "identity": Transform("identity", _identity, "the series as given"),
    "diff": Transform("diff", _diff, "x[t+lag] - x[t]; params: lag"),
    "block_mean": Transform("block_mean", _block_mean,
                            "mean over consecutive blocks; params: scale"),
    "fold": Transform("fold", _fold,
                      "rows of length `period`, read column-wise, so equal phases are adjacent; "
                      "params: period"),
    "abs": Transform("abs", _abs, "absolute value of each element"),
}


# ---- nulls ---------------------------------------------------------------------------------

def _permute(x, rng):
    return rng.permutation(_as_seq(x))


def _block_permute(x, rng, block: int):
    """Shuffle the order of consecutive blocks; content inside each block is kept."""
    x = _as_seq(x)
    m = len(x) // block
    if block < 1 or m < 2:
        raise ValueError(f"block {block} leaves {m} blocks")
    head = x[: m * block].reshape(m, block)[rng.permutation(m)].ravel()
    return np.concatenate([head, x[m * block:]])


def _aaft(x, rng):
    """Amplitude-adjusted Fourier surrogate: keeps the values exactly and the power spectrum
    approximately; destroys nonlinear structure."""
    x = _as_seq(x)
    n = len(x)
    order = np.argsort(x)
    g = np.sort(rng.standard_normal(n))
    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.arange(n)
    y = g[ranks]  # Gaussian with the rank order of x
    f = np.fft.rfft(y)
    ph = rng.uniform(0, 2 * np.pi, len(f))
    ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0
    y2 = np.fft.irfft(np.abs(f) * np.exp(1j * ph), n)
    out = np.empty(n)
    out[np.argsort(y2)] = np.sort(x)
    return out


def _cycle_rotate(x, rng, period: int):
    """Write the series in rows of length `period` and rotate each row by its own random
    offset. Keeps local structure inside each cycle; destroys phase alignment across cycles."""
    x = _as_seq(x)
    m = len(x) // period
    if period < 2 or m < 2:
        raise ValueError(f"period {period} leaves {m} cycles")
    rows = x[: m * period].reshape(m, period)
    idx = (np.arange(period)[None, :] + rng.integers(0, period, size=(m, 1))) % period
    rot = np.take_along_axis(rows, idx, axis=1).ravel()
    return np.concatenate([rot, x[m * period:]])


NULLS = {
    "permute": NullModel("permute", _permute, "full permutation: tests any order structure"),
    "block_permute": NullModel("block_permute", _block_permute,
                               "shuffle blocks of length `block`: tests structure between blocks"),
    "aaft": NullModel("aaft", _aaft,
                      "amplitude-adjusted phase randomization: keeps values and spectrum; "
                      "tests nonlinear structure"),
    "cycle_rotate": NullModel("cycle_rotate", _cycle_rotate,
                              "rotate each cycle of length `period` randomly: tests phase-locked "
                              "periodicity at that period"),
}


def fold_periods(n: int, max_cycles_min: int = 8, dense_to: int = 64, ratio: float = 1.15) -> list[int]:
    """Candidate periods: every integer up to `dense_to`, then geometric up to n/8."""
    hi = n // max_cycles_min
    ps = list(range(2, min(dense_to, hi) + 1))
    p = float(dense_to)
    while True:
        p *= ratio
        q = int(round(p))
        if q > hi:
            break
        if q > ps[-1]:
            ps.append(q)
    return ps


class SequenceAdapter(Adapter):
    def __init__(self, bins: int = 16):
        super().__init__("sequence", dict(TRANSFORMS), dict(NULLS), bins)

    def encode(self, out) -> np.ndarray:
        return symbolize(out, self.bins)

    def split(self, data, heldout_frac, seed):
        x = _as_seq(data)
        k = int(round(len(x) * (1 - heldout_frac)))
        return x[:k], x[k:], {"method": "contiguous_tail"}

    def describe(self, data) -> dict:
        x = _as_seq(data)
        fin = np.isfinite(x)
        v = x[fin]
        return {"shape": "sequence", "n": int(len(x)), "n_missing": int((~fin).sum()),
                "n_unique": int(len(np.unique(v))), "min": float(v.min()), "max": float(v.max()),
                "mean": float(v.mean()), "sd": float(v.std())}

    def survey(self, data, n_min=None) -> list[tuple[TransformSpec, NullSpec]]:
        n = len(_as_seq(data))
        n_short = min(n, n_min) if n_min else n
        battery = [
            (TransformSpec.of("identity"), NullSpec("permute")),
            (TransformSpec.of("identity"), NullSpec("aaft")),
        ]
        s = 2
        while n // s >= 64 and n_short // s >= 16:
            battery.append((TransformSpec.of(("block_mean", {"scale": s})),
                            NullSpec("block_permute", {"block": s})))
            s *= 2
        for p in fold_periods(n_short):
            battery.append((TransformSpec.of(("fold", {"period": p})),
                            NullSpec("cycle_rotate", {"period": p})))
        return battery
