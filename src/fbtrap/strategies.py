"""Strategy families, parameter validation, and causal signal functions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import config

# Family schemas: required integer/float parameters and their bounds.
SCHEMAS: dict[str, dict[str, tuple[float, float]]] = {
    "sma_cross": {"fast": (2, 1000), "slow": (2, 2000)},
    "ema_cross": {"fast": (2, 1000), "slow": (2, 2000)},
    "breakout": {"lookback": (2, 2000)},
    "rsi_reversion": {"period": (2, 200), "lower": (1, 49), "upper": (51, 99)},
    "ts_momentum": {"lookback": (1, 2000), "threshold": (0.0, 1.0)},
}


def normalize_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Validate a spec and return a canonical copy with defaults filled."""
    if not isinstance(spec, dict):
        raise ValueError("spec must be a dict")
    family = spec.get("family")
    if family not in SCHEMAS:
        raise ValueError(f"unknown family {family!r}")
    params = spec.get("params")
    if not isinstance(params, dict):
        raise ValueError("spec['params'] must be a dict")
    schema = SCHEMAS[family]
    unknown = set(params) - set(schema)
    if unknown:
        raise ValueError(f"unknown parameters for {family}: {sorted(unknown)}")
    missing = set(schema) - set(params)
    if missing:
        raise ValueError(f"missing parameters for {family}: {sorted(missing)}")
    clean: dict[str, Any] = {}
    for name, (lo, hi) in schema.items():
        value = params[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"parameter {name} must be numeric")
        if value < lo or value > hi:
            raise ValueError(f"parameter {name}={value} outside [{lo}, {hi}]")
        if name == "threshold":
            clean[name] = float(value)
        else:
            if isinstance(value, float) and not value.is_integer():
                raise ValueError(f"parameter {name} must be an integer")
            clean[name] = int(value)
    if family in ("sma_cross", "ema_cross") and clean["fast"] >= clean["slow"]:
        raise ValueError("fast must be smaller than slow")
    if family == "rsi_reversion" and clean["lower"] >= clean["upper"]:
        raise ValueError("lower must be smaller than upper")
    direction = spec.get("direction", "long_short")
    if direction not in config.DIRECTIONS:
        raise ValueError(f"unknown direction {direction!r}")
    return {"family": family, "params": clean, "direction": direction}


def _apply_direction(signal: np.ndarray, direction: str) -> np.ndarray:
    s = np.clip(signal, -1, 1).astype(float)
    if direction == "long_only":
        s = np.where(s < 0, 0.0, s)
    return np.asarray(s, dtype=float)


def _sma(values: np.ndarray, window: int) -> np.ndarray:
    return np.asarray(
        pd.Series(values, dtype=float).rolling(window=window, min_periods=window).mean().to_numpy(),
        dtype=float,
    )


def _ema(values: np.ndarray, span: int) -> np.ndarray:
    return np.asarray(
        pd.Series(values, dtype=float).ewm(span=span, adjust=False).mean().to_numpy(),
        dtype=float,
    )


def _rsi(values: np.ndarray, period: int) -> np.ndarray:
    s = pd.Series(values, dtype=float)
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.where(avg_loss != 0.0, 100.0).where(avg_gain != 0.0, 0.0)
    return np.asarray(rsi.to_numpy(), dtype=float)


def _breakout_signal(prices: np.ndarray, lookback: int) -> np.ndarray:
    """Donchian breakout on previous n bars; hold the last signal otherwise."""
    s = pd.Series(prices, dtype=float)
    high = s.shift(1).rolling(lookback, min_periods=lookback).max()
    low = s.shift(1).rolling(lookback, min_periods=lookback).min()
    raw = pd.Series(np.nan, index=s.index, dtype=float)
    raw[s > high] = 1.0
    raw[s < low] = -1.0
    raw.iloc[:lookback] = 0.0
    filled = raw.ffill().fillna(0.0)
    return np.asarray(filled.to_numpy(), dtype=float)


def signal_from_prices(spec: dict[str, Any], prices: np.ndarray) -> np.ndarray:
    """Compute s_t for bars t=1..T from prices P_0..P_T.

    Returns an array of length T. `prices` must have length T+1. The value
    at index t-1 is the signal computed from P_0..P_t (F_t-measurable).
    """
    norm = normalize_spec(spec)
    p = np.asarray(prices, dtype=float)
    if p.ndim != 1 or len(p) < 2:
        raise ValueError("prices must be a 1-D array with at least 2 points")
    bars = p[1:]  # prices P_1..P_T at the close of each bar
    family = norm["family"]
    params = norm["params"]

    if family == "sma_cross":
        fast = _sma(bars, params["fast"])
        slow = _sma(bars, params["slow"])
        valid = np.isfinite(fast) & np.isfinite(slow)
        raw = np.where(valid, np.sign(np.nan_to_num(fast - slow)), 0.0)
    elif family == "ema_cross":
        fast = _ema(bars, params["fast"])
        slow = _ema(bars, params["slow"])
        raw = np.sign(fast - slow)
    elif family == "breakout":
        raw = _breakout_signal(bars, params["lookback"])
    elif family == "rsi_reversion":
        rsi = _rsi(bars, params["period"])
        lower = params["lower"]
        upper = params["upper"]
        mid_low = (lower + 50.0) / 2.0
        mid_high = (upper + 50.0) / 2.0
        # Entry events and exits near the midpoint, then carry state forward.
        long_events = pd.Series(np.nan, index=range(len(bars)), dtype=float)
        long_events[rsi < lower] = 1.0
        long_events[rsi >= mid_low] = 0.0
        short_events = pd.Series(np.nan, index=range(len(bars)), dtype=float)
        short_events[rsi > upper] = 1.0
        short_events[rsi <= mid_high] = 0.0
        long_state = long_events.ffill().fillna(0.0).to_numpy()
        short_state = short_events.ffill().fillna(0.0).to_numpy()
        raw = long_state - short_state
    elif family == "ts_momentum":
        n = params["lookback"]
        theta = params["threshold"]
        s = pd.Series(bars, dtype=float)
        log_ret = np.log(s / s.shift(n)).to_numpy()
        raw = np.where(
            np.isfinite(log_ret) & (np.abs(log_ret) > theta),
            np.sign(np.nan_to_num(log_ret)),
            0.0,
        )
    else:  # pragma: no cover - normalize_spec rejects unknown families
        raise ValueError(f"unknown family {family}")

    return np.asarray(
        _apply_direction(np.asarray(raw, dtype=float), norm["direction"]), dtype=float
    )


def signal(spec: dict[str, Any], prices: np.ndarray) -> np.ndarray:
    """Public alias used across the code base."""
    return signal_from_prices(spec, prices)


def enumerate_specs(
    families: list[str] | tuple[str, ...] | None = None,
    direction: str | None = None,
) -> list[dict[str, Any]]:
    """Return the versioned parameter grid as a list of specs."""
    fams = list(config.FAMILIES) if families is None else list(families)
    dirs = list(config.DIRECTIONS) if direction is None else [direction]
    specs: list[dict[str, Any]] = []
    for fam in fams:
        if fam not in SCHEMAS:
            raise ValueError(f"unknown family {fam!r}")
        for d in dirs:
            if fam in ("sma_cross", "ema_cross"):
                for fast in config.SMA_FAST:
                    for slow in config.SMA_SLOW:
                        if fast < slow:
                            specs.append(
                                {
                                    "family": fam,
                                    "params": {"fast": fast, "slow": slow},
                                    "direction": d,
                                }
                            )
            elif fam == "breakout":
                for lb in config.BREAKOUT_LOOKBACK:
                    specs.append(
                        {
                            "family": fam,
                            "params": {"lookback": lb},
                            "direction": d,
                        }
                    )
            elif fam == "rsi_reversion":
                for period in config.RSI_PERIOD:
                    for lower in config.RSI_LOWER:
                        for upper in config.RSI_UPPER:
                            specs.append(
                                {
                                    "family": fam,
                                    "params": {
                                        "period": period,
                                        "lower": lower,
                                        "upper": upper,
                                    },
                                    "direction": d,
                                }
                            )
            elif fam == "ts_momentum":
                for lb in config.TS_LOOKBACK:
                    for th in config.TS_THRESHOLD:
                        specs.append(
                            {
                                "family": fam,
                                "params": {"lookback": lb, "threshold": th},
                                "direction": d,
                            }
                        )
    return specs
