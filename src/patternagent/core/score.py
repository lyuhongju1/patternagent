"""Description length of a symbol stream.

Coders: lzma, zlib, `markov` (exact adaptive code length of an order-1 Markov model with the
Krichevsky-Trofimov estimator) and `local` (adaptive order-0 code with forgetting). markov
captures dependence between neighbours; local captures a drifting value distribution, which
is what folding a periodic series produces. The default `best` scores with both and corrects
the p-value for the choice. A raw minimum of code lengths would not work, since the two
coders have different baselines on shuffled data. Results are in bits.
Constant header bytes cancel in every real-vs-shuffle comparison.
"""
from __future__ import annotations

import lzma
import zlib

import numpy as np
from scipy.signal import lfilter
from scipy.special import gammaln

CODERS = ("lzma", "zlib", "markov", "local")
COMPOSITES = {"best": ("markov", "local")}
COMPRESSORS = CODERS + tuple(COMPOSITES)
DEFAULT_COMPRESSOR = "best"


def coders_for(compressor: str) -> tuple[str, ...]:
    """A single coder, or the coders of a composite. A composite is scored coder by coder and
    the smallest p-value is multiplied by the number of coders (see null.p_value)."""
    if compressor in COMPOSITES:
        return COMPOSITES[compressor]
    if compressor in CODERS:
        return (compressor,)
    raise ValueError(f"unknown compressor {compressor!r}; choose one of {COMPRESSORS}")


def _lzma(b: bytes) -> int:
    # lc=4: literals are coded in the context of the previous byte's top 4 bits, which
    # `_spread` makes equal to the previous symbol (for alphabets up to 16).
    dict_size = max(1 << 12, 1 << (max(len(b), 1) - 1).bit_length())
    filt = [{"id": lzma.FILTER_LZMA2, "preset": 6, "dict_size": dict_size,
             "lc": 4, "lp": 0, "pb": 0}]
    return 8 * len(lzma.compress(b, format=lzma.FORMAT_RAW, filters=filt))


def _zlib(b: bytes) -> int:
    return 8 * len(zlib.compress(b, 9))


def kt_bits(s: np.ndarray, order: int, alphabet: int | None = None) -> float:
    """Adaptive KT code length (bits) of symbol stream `s` under an order-`order` model."""
    s = np.asarray(s, dtype=np.int64).ravel()
    K = int(alphabet if alphabet is not None else s.max(initial=0) + 1)
    n = len(s)
    if n <= order:
        return float(n * np.log2(max(K, 2)))
    ctx = np.zeros(n - order, dtype=np.int64)
    for j in range(order):
        ctx = ctx * K + s[j : n - order + j]
    tgt = s[order:]
    _, cnt = np.unique(ctx * K + tgt, return_counts=True)
    _, ctx_cnt = np.unique(ctx, return_counts=True)
    m = len(ctx_cnt)
    # KT: P = prod_ctx Gamma(K/2)/Gamma(N+K/2) * prod_s Gamma(n_s+1/2)/Gamma(1/2);
    # symbols never seen in a context contribute a factor of 1.
    nats = (gammaln(ctx_cnt + K / 2).sum() - m * gammaln(K / 2)
            + len(cnt) * gammaln(0.5) - gammaln(cnt + 0.5).sum())
    # the first `order` symbols are sent uniformly
    return float(nats / np.log(2) + order * np.log2(K))


def local_bits(s: np.ndarray, alphabet: int | None = None, block: int = 16,
               decays: tuple[float, ...] = (0.5, 0.8, 0.95)) -> float:
    """Adaptive order-0 code with forgetting: block b is coded with KT probabilities from
    exponentially decayed counts of the blocks before it. Captures a slowly drifting value
    distribution. Minimized over a few fixed decay rates, plus log2(#decays) bits."""
    s = np.asarray(s, dtype=np.int64).ravel()
    K = int(alphabet if alphabet is not None else s.max(initial=0) + 1)
    nb = -(-len(s) // block)
    pad = np.full(nb * block, -1)
    pad[: len(s)] = s
    blocks = pad.reshape(nb, block)
    C = np.stack([(blocks == k).sum(axis=1) for k in range(K)], axis=1).astype(float)
    prev = np.vstack([np.zeros((1, K)), C[:-1]])  # counts of block b-1, aligned with block b
    best = np.inf
    for lam in decays:
        D = lfilter([1.0], [1.0, -lam], prev, axis=0)  # D_b = lam * D_{b-1} + C_{b-1}
        logp = np.log2((D + 0.5) / (D.sum(axis=1, keepdims=True) + K / 2))
        best = min(best, float(-(C * logp).sum()))
    return float(best + np.log2(len(decays)))


def _spread(s: np.ndarray) -> bytes:
    """Put the symbol in the high nibble (s*16, capped at 255), so byte-oriented coders that
    use the high bits of the previous byte as context see the symbol. Data-independent, so
    real and shuffled streams are serialized identically. Exact for alphabets up to 16."""
    return np.minimum(s.astype(np.uint16) * 16, 255).astype(np.uint8).tobytes()


def code_bits(symbols: np.ndarray, method: str = "lzma", alphabet: int | None = None) -> float:
    s = np.ascontiguousarray(np.asarray(symbols, dtype=np.uint8).ravel())
    if method == "lzma":
        return float(_lzma(_spread(s)))
    if method == "zlib":
        return float(_zlib(s.tobytes()))
    if method == "markov":
        # fixed order 1: an order-0 code is identical for every permutation, so a minimum
        # over orders would collapse the null distribution
        return kt_bits(s, 1, alphabet)
    if method == "local":
        return local_bits(s, alphabet)
    raise ValueError(f"unknown coder {method!r}; choose one of {CODERS}")


def entropy_bits(symbols: np.ndarray) -> float:
    """Plug-in Shannon entropy per symbol (bits)."""
    _, c = np.unique(np.asarray(symbols).ravel(), return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def mutual_info_bits(a: np.ndarray, b: np.ndarray) -> float:
    """Plug-in mutual information between two symbol arrays (bits; biased upward)."""
    a = np.asarray(a, dtype=np.int64).ravel()
    b = np.asarray(b, dtype=np.int64).ravel()
    joint = a * (int(b.max(initial=0)) + 1) + b
    return entropy_bits(a) + entropy_bits(b) - entropy_bits(joint)
