"""Turn transform outputs into symbol streams for scoring.

Every transform output is symbolized with equal-frequency bins computed from that output
itself. Real data and each shuffle are therefore binned separately, and the score measures
ordering and dependence, not the shape of the marginal distribution. Missing values get
their own symbol.
"""
from __future__ import annotations

import numpy as np

DEFAULT_BINS = 16


def symbolize(x: np.ndarray, k: int = DEFAULT_BINS) -> np.ndarray:
    """Equal-frequency binning of a 1D numeric array into symbols 0..k-1 (k for NaN)."""
    x = np.asarray(x, dtype=float).ravel()
    if not 2 <= k <= 255:
        raise ValueError(f"bins must be in [2, 255], got {k}")
    out = np.full(x.shape, k, dtype=np.uint8)
    ok = np.isfinite(x)
    if ok.any():
        v = x[ok]
        edges = np.unique(np.quantile(v, np.linspace(0, 1, k + 1)[1:-1]))
        out[ok] = np.searchsorted(edges, v, side="right").astype(np.uint8)
    return out


def codes(x: np.ndarray, k: int = 255) -> np.ndarray:
    """Integer category codes (already discrete data) folded into a byte alphabet."""
    x = np.asarray(x).ravel()
    _, inv = np.unique(x, return_inverse=True)
    if inv.max(initial=0) >= k:
        raise ValueError(f"{inv.max() + 1} categories exceed the byte alphabet ({k}); bin first")
    return inv.astype(np.uint8)
