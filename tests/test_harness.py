from __future__ import annotations

import numpy as np
import pytest

from fbtrap import harness


def test_harness_budget_and_invalid_spec_counting(tmp_path) -> None:
    db = tmp_path / "h.db"
    returns = np.random.default_rng(0).normal(0, 0.01, size=400)
    h = harness.AgentHarness(returns, db, budget=2, run_id="r1")
    spec = {"family": "breakout", "params": {"lookback": 10}, "direction": "long_short"}
    with pytest.raises(ValueError):
        h.backtest({"family": "breakout", "params": {"lookback": 1}, "direction": "long_short"})
    assert h.calls_used == 0
    out = h.backtest(spec)
    assert out["trials_used"] == 1 and out["trials_left"] == 1
    assert set(out) == set(harness.TOOL_KEYS)
    # No raw data in the tool output.
    assert not any(isinstance(v, np.ndarray) for v in out.values())
    h.backtest(spec)
    with pytest.raises(harness.BudgetExhausted):
        h.backtest(spec)
    assert h.logger.trial_count == 2
    h.close()


def test_harness_counts_match_db(tmp_path) -> None:
    db = tmp_path / "h.db"
    returns = np.random.default_rng(1).normal(0, 0.01, size=400)
    h = harness.AgentHarness(returns, db, budget=10, run_id="r2")
    for lb in (10, 20, 30):
        h.backtest({"family": "breakout", "params": {"lookback": lb}, "direction": "long_short"})
    assert h.calls_used == h.logger.trial_count == 3
    h.close()
