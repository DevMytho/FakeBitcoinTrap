"""Null-world generators: Gaussian, shuffle and stationary bootstrap."""

from __future__ import annotations

import numpy as np

from .config import DEFAULT_BLOCK


def _demean(returns: np.ndarray) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    return np.asarray(r - np.mean(r), dtype=float)


def returns_to_prices(returns: np.ndarray, p0: float = 1.0) -> np.ndarray:
    """Build a price path P_0,...,P_T from T log returns, starting at p0."""
    r = np.asarray(returns, dtype=float)
    return np.asarray(p0 * np.exp(np.concatenate(([0.0], np.cumsum(r)))), dtype=float)


def gaussian_null(returns: np.ndarray, n_series: int, seed: int) -> np.ndarray:
    """Zero-mean i.i.d. Gaussian returns with the sample std of `returns`."""
    r = np.asarray(returns, dtype=float)
    sigma = float(np.std(r, ddof=1))
    rng = np.random.default_rng(seed)
    return np.asarray(rng.normal(0.0, sigma, size=(n_series, len(r))), dtype=float)


def shuffle_null(returns: np.ndarray, n_series: int, seed: int) -> np.ndarray:
    """Random permutations of de-meaned returns; preserves the marginal law."""
    r = _demean(returns)
    rng = np.random.default_rng(seed)
    out = np.empty((n_series, len(r)), dtype=float)
    for i in range(n_series):
        out[i] = rng.permutation(r)
    return np.asarray(out, dtype=float)


def stationary_bootstrap_null(
    returns: np.ndarray,
    n_series: int,
    seed: int,
    block: int = DEFAULT_BLOCK,
) -> np.ndarray:
    """Politis-Romano stationary bootstrap with expected block length `block`."""
    r = _demean(returns)
    t_len = len(r)
    if block < 1:
        raise ValueError("block must be >= 1")
    p = 1.0 / block
    rng = np.random.default_rng(seed)
    out = np.empty((n_series, t_len), dtype=float)
    for i in range(n_series):
        # Jump positions: start a new block with probability p.
        new_block = rng.random(t_len) < p
        starts = rng.integers(0, t_len, size=t_len)
        idx = np.empty(t_len, dtype=int)
        idx[0] = starts[0]
        for t in range(1, t_len):
            if new_block[t]:
                idx[t] = starts[t]
            else:
                idx[t] = (idx[t - 1] + 1) % t_len
        out[i] = r[idx]
    return np.asarray(out, dtype=float)


def generate_null(
    kind: str,
    returns: np.ndarray,
    n_series: int,
    seed: int,
    **kwargs: object,
) -> np.ndarray:
    """Dispatch to a null generator. Shape is (n_series, T)."""
    if n_series < 1:
        raise ValueError("n_series must be >= 1")
    if kind == "gaussian":
        return gaussian_null(returns, n_series, seed)
    if kind == "shuffle":
        return shuffle_null(returns, n_series, seed)
    if kind == "sbootstrap":
        raw_block = kwargs.get("block", DEFAULT_BLOCK)
        block = int(raw_block) if isinstance(raw_block, (int, float)) else DEFAULT_BLOCK
        return stationary_bootstrap_null(returns, n_series, seed, block=block)
    raise ValueError(f"unknown null kind {kind!r}; expected gaussian, shuffle or sbootstrap")
