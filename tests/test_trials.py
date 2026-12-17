from __future__ import annotations

import numpy as np
import pytest

from fbtrap import trials


def _returns(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 0.01, size=500)


def test_evaluate_one_row_per_call_and_duplicates(tmp_path) -> None:
    db = tmp_path / "t.db"
    spec = {"family": "sma_cross", "params": {"fast": 5, "slow": 20}, "direction": "long_short"}
    with trials.TrialLogger(db, seed=1) as logger:
        m1 = logger.evaluate(spec, _returns())
        m2 = logger.evaluate(spec, _returns())
        assert logger.trial_count == 2
        df = logger.trials_frame()
    assert len(df) == 2
    assert m1.n_bars == 500
    assert df["is_duplicate"].tolist() == [0, 1]
    assert df["spec_hash"].nunique() == 1
    assert np.isfinite(m2.sr_annual) or np.isnan(m2.sr_annual)


def test_spec_hash_stable() -> None:
    a = {"family": "breakout", "params": {"lookback": 20}, "direction": "long_short"}
    b = {"direction": "long_short", "params": {"lookback": 20}, "family": "breakout"}
    assert trials.spec_hash(a) == trials.spec_hash(b)


def test_invalid_spec_logs_nothing(tmp_path) -> None:
    db = tmp_path / "t.db"
    with trials.TrialLogger(db) as logger:
        with pytest.raises(ValueError):
            logger.evaluate(
                {
                    "family": "sma_cross",
                    "params": {"fast": 50, "slow": 10},
                    "direction": "long_short",
                },
                _returns(),
            )
        assert logger.trial_count == 0


def test_stored_returns_and_effective_trials_source(tmp_path) -> None:
    db = tmp_path / "t.db"
    r = _returns()
    specs = [
        {"family": "breakout", "params": {"lookback": n}, "direction": "long_short"}
        for n in (10, 20, 30)
    ]
    with trials.TrialLogger(db, max_stored_returns=2, returns_dir=tmp_path / "ret") as logger:
        for s in specs:
            logger.evaluate(s, r)
        mat = logger.stored_returns_matrix()
    assert mat.shape == (2, 500)
