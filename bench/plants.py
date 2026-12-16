"""Planted-pattern generators for the Sequence benchmark.

Each generator takes (strength, rng, n) and returns (data, truth). `truth` holds the planted
parameters the criteria need (e.g. the period). Strength 0 is not used; noise plants are
separate.
"""
from __future__ import annotations

import numpy as np

N_DEFAULT = 4000


def noise_gauss(strength, rng, n=N_DEFAULT):
    return rng.standard_normal(n), {}


def noise_t3(strength, rng, n=N_DEFAULT):
    return rng.standard_t(3, n), {}


def noise_ints(strength, rng, n=N_DEFAULT):
    """Few distinct values: exercises ties in the symbolization."""
    return rng.integers(0, 5, n).astype(float), {}


def periodic(amp, rng, n=N_DEFAULT):
    P = int(rng.integers(5, 61))
    phase = rng.uniform(0, 2 * np.pi)
    t = np.arange(n)
    return amp * np.sin(2 * np.pi * t / P + phase) + rng.standard_normal(n), {"period": P}


def ar1(rho, rng, n=N_DEFAULT):
    e = rng.standard_normal(n + 200)
    x = np.zeros(n + 200)
    for i in range(1, n + 200):
        x[i] = rho * x[i - 1] + e[i]
    return x[200:], {}


def arch1(alpha, rng, n=N_DEFAULT):
    """ARCH(1): uncorrelated values whose size clusters. Flat spectrum, nonlinear dependence."""
    e = rng.standard_normal(n + 200)
    x = np.zeros(n + 200)
    for i in range(1, n + 200):
        x[i] = np.sqrt((1 - alpha) + alpha * x[i - 1] ** 2) * e[i]
    return x[200:], {}


def levels(delta, rng, n=N_DEFAULT, mean_seg=200):
    """Piecewise-constant mean (segments of geometric length, mean 200) plus unit noise."""
    mu = np.empty(n)
    i = 0
    while i < n:
        L = int(rng.geometric(1 / mean_seg))
        mu[i : i + L] = rng.normal(0, delta)
        i += L
    return mu + rng.standard_normal(n), {}


NOISE = {"noise_gauss": noise_gauss, "noise_t3": noise_t3, "noise_ints": noise_ints}
PLANTS = {"periodic": periodic, "ar1": ar1, "arch1": arch1, "levels": levels}
STRENGTHS = {
    "periodic": [0.1, 0.2, 0.3, 0.5, 0.8],
    "ar1": [0.05, 0.1, 0.15, 0.2, 0.3],
    "arch1": [0.1, 0.2, 0.3, 0.5, 0.7],
    "levels": [0.1, 0.2, 0.3, 0.5, 0.8],
}
