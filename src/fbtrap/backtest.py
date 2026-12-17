"""Vectorised backtest: one-bar signal shift, proportional costs, metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import DEFAULT_COST


@dataclass(frozen=True)
class BacktestResult:
    returns: np.ndarray
    position: np.ndarray
    turnover: np.ndarray


def positions_from_signal(signal: np.ndarray) -> np.ndarray:
    """position[t] = signal[t-1]; the first bar is flat."""
    s = np.asarray(signal, dtype=float)
    pos = np.zeros_like(s, dtype=float)
    if len(s) > 1:
        pos[1:] = s[:-1]
    return pos


def run(signal: np.ndarray, returns: np.ndarray, cost: float = DEFAULT_COST) -> BacktestResult:
    """Run the backtest and return strategy returns, positions and turnover."""
    s = np.asarray(signal, dtype=float)
    r = np.asarray(returns, dtype=float)
    if s.shape != r.shape:
        raise ValueError(f"signal shape {s.shape} does not match returns shape {r.shape}")
    if cost < 0:
        raise ValueError("cost must be >= 0")
    pos = positions_from_signal(s)
    prev = np.concatenate(([0.0], pos[:-1]))
    turnover = np.abs(pos - prev)
    strat_returns = pos * r - cost * turnover
    return BacktestResult(returns=strat_returns, position=pos, turnover=turnover)


def drawdown(strategy_returns: np.ndarray) -> float:
    """Maximum drawdown (<= 0) of the compounded equity curve."""
    r = np.asarray(strategy_returns, dtype=float)
    if len(r) == 0:
        return 0.0
    equity = np.exp(np.cumsum(r))
    peak = np.maximum.accumulate(equity)
    return float(np.min(equity / peak - 1.0))


def total_return(strategy_returns: np.ndarray) -> float:
    r = np.asarray(strategy_returns, dtype=float)
    if len(r) == 0:
        return 0.0
    return float(np.exp(np.sum(r)) - 1.0)


def turnover_per_bar(turnover: np.ndarray) -> float:
    t = np.asarray(turnover, dtype=float)
    return float(np.mean(t)) if len(t) else 0.0
