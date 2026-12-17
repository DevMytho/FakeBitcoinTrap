"""Sharpe, PSR, expected max Sharpe, DSR, effective trials, MC p-value."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats as sps

from .config import A_BARS_PER_YEAR

EULER_MASCHERONI = 0.5772156649015329


def sharpe(returns: np.ndarray) -> float:
    """Per-bar Sharpe ratio (mean / std with ddof=1). NaN if undefined."""
    r = np.asarray(returns, dtype=float)
    if len(r) < 2:
        return float("nan")
    sd = float(np.std(r, ddof=1))
    if not np.isfinite(sd) or sd == 0.0:
        return float("nan")
    return float(np.mean(r) / sd)


def annualised_sharpe(returns: np.ndarray) -> float:
    """Per-bar Sharpe scaled by sqrt(A), A = 8760 for hourly crypto."""
    return sharpe(returns) * math.sqrt(A_BARS_PER_YEAR)


def skewness(returns: np.ndarray) -> float:
    """Unbiased sample skewness (matches scipy.stats.skew(bias=False))."""
    r = np.asarray(returns, dtype=float)
    n = len(r)
    if n < 3:
        return float("nan")
    x = r - np.mean(r)
    m2 = float(np.mean(x * x))
    if m2 == 0.0:
        return float("nan")
    m3 = float(np.mean(x * x * x))
    return float(math.sqrt(n * (n - 1)) / (n - 2) * m3 / (m2**1.5))


def kurtosis(returns: np.ndarray) -> float:
    """Raw (non-excess) kurtosis; normal = 3 (matches scipy bias=False)."""
    r = np.asarray(returns, dtype=float)
    n = len(r)
    if n < 4:
        return float("nan")
    x = r - np.mean(r)
    m2 = float(np.mean(x * x))
    if m2 == 0.0:
        return float("nan")
    m4 = float(np.mean(x**4))
    g2 = m4 / (m2 * m2) - 3.0
    unbiased_excess = (n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * g2 + 6.0)
    return float(3.0 + unbiased_excess)


def sr_variance_factor(sr_hat: float, skew: float, kurt: float) -> float:
    """Variance factor 1 - skew*SR + (kurt-1)/4 * SR^2 (per-bar SR)."""
    return 1.0 - skew * sr_hat + 0.25 * (kurt - 1.0) * sr_hat * sr_hat


def psr(sr_hat: float, sr_star: float, t_bars: int, skew: float, kurt: float) -> float:
    """Probabilistic Sharpe ratio: P(true SR > sr_star), per-bar units."""
    if t_bars < 2:
        return float("nan")
    denom_sq = sr_variance_factor(sr_hat, skew, kurt)
    if not np.isfinite(denom_sq) or denom_sq <= 0:
        return float("nan")
    z = (sr_hat - sr_star) * math.sqrt(t_bars - 1) / math.sqrt(denom_sq)
    return float(sps.norm.cdf(z))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Expected maximum per-bar Sharpe among N independent zero-mean trials."""
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if n_trials == 1:
        return 0.0
    if var_sr < 0:
        raise ValueError("var_sr must be >= 0")
    n = float(n_trials)
    b = float(sps.norm.isf(1.0 / n))
    a = float(sps.norm.isf(1.0 / (n * math.e))) - b
    return math.sqrt(var_sr) * (b + EULER_MASCHERONI * a)


def dsr(
    sr_hat: float,
    n_trials: int,
    var_sr: float,
    t_bars: int,
    skew: float,
    kurt: float,
) -> float:
    """Deflated Sharpe ratio: PSR evaluated at the luck benchmark SR_0(N)."""
    sr0 = expected_max_sharpe(n_trials, var_sr)
    return psr(sr_hat, sr0, t_bars, skew, kurt)


def effective_trials(returns_matrix: np.ndarray) -> float:
    """Participation-ratio effective number of trials from trial returns.

    `returns_matrix` has shape (n_trials, T).
    """
    m = np.asarray(returns_matrix, dtype=float)
    if m.ndim != 2:
        raise ValueError("returns_matrix must be 2-D")
    n = m.shape[0]
    if n == 0:
        return 0.0
    if n == 1:
        return 1.0
    sd = np.std(m, axis=1, ddof=1)
    keep = sd > 0
    if keep.sum() == 0:
        return 1.0
    if keep.sum() == 1:
        return 1.0
    corr = np.corrcoef(m[keep])
    corr = np.nan_to_num(corr, nan=0.0)
    eigvals = np.linalg.eigvalsh(corr)
    eigvals = np.clip(eigvals, 0.0, None)
    denom = float(np.sum(eigvals**2))
    if denom == 0.0:
        return float(min(max(1.0, n), n))
    neff = float(np.sum(eigvals) ** 2 / denom)
    return float(min(max(neff, 1.0), float(n)))


def mc_pvalue(observed_best: float, null_bests: np.ndarray) -> float:
    """Monte Carlo data-snooping p-value (1 + #{M_b >= obs}) / (B + 1)."""
    null = np.asarray(null_bests, dtype=float)
    b = len(null)
    count = int(np.sum(null >= observed_best))
    return float((1 + count) / (b + 1))
