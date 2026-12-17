"""Project-wide constants and versioned search grids."""

from __future__ import annotations

from typing import Any

# Hourly crypto trades continuously: 24 * 365 bars per year.
A_BARS_PER_YEAR = 24 * 365

# Default proportional cost per unit of turnover: 10 bps.
DEFAULT_COST = 0.001

# Final 12 months of real data are held out.
HOLDOUT_DAYS = 365

# Default block length (hours) for the stationary bootstrap.
DEFAULT_BLOCK = 24

# Default seed for experiments.
DEFAULT_SEED = 0

# Hard cap on scored harness calls per subject-agent run.
HARNESS_BUDGET = 500

# Grid version. Change this whenever the grid below changes.
GRID_VERSION = "1"

# Exact parameter grids. Keep deterministic and sorted.
SMA_FAST = list(range(5, 101, 5))
SMA_SLOW = list(range(20, 501, 10))
BREAKOUT_LOOKBACK = list(range(10, 401, 10))
RSI_PERIOD = list(range(5, 51, 5))
RSI_LOWER = list(range(10, 41, 10))
RSI_UPPER = list(range(60, 91, 10))
TS_LOOKBACK = list(range(5, 501, 25))
TS_THRESHOLD = [0.0, 0.01, 0.02]

DIRECTIONS = ("long_short", "long_only")

FAMILIES = (
    "sma_cross",
    "ema_cross",
    "breakout",
    "rsi_reversion",
    "ts_momentum",
)

SAMPLE_DTYPES: dict[str, Any] = {"returns": "float32"}
