from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose

from fbtrap import generators, strategies


def test_sma_cross_hand_computed() -> None:
    # prices P0..P4; bars use P1..P4. fast=2, slow=3.
    prices = np.array([1.0, 1.0, 2.0, 3.0, 4.0])
    spec = {
        "family": "sma_cross",
        "params": {"fast": 2, "slow": 3},
        "direction": "long_short",
    }
    sig = strategies.signal(spec, prices)
    # bars = [1,2,3,4]
    # bar3: sma2=2.5, sma3=2.0 -> +1; bar4: 3.5 vs 3.0 -> +1
    assert_allclose(sig, [0.0, 0.0, 1.0, 1.0])
    long_only = dict(spec, direction="long_only")
    down = strategies.signal(long_only, np.array([4.0, 3.0, 2.0, 1.0, 0.5]))
    assert np.all(down >= 0.0)


def test_signal_length_matches_returns() -> None:
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, size=100)
    prices = generators.returns_to_prices(r)
    for spec in strategies.enumerate_specs()[:50]:
        sig = strategies.signal(spec, prices)
        assert sig.shape == (100,)
        assert np.all(np.isin(sig, [-1.0, 0.0, 1.0]))


def test_validation_errors() -> None:
    bad = [
        {"family": "nope", "params": {}, "direction": "long_short"},
        {"family": "sma_cross", "params": {"fast": 10}, "direction": "long_short"},
        {
            "family": "sma_cross",
            "params": {"fast": 50, "slow": 50},
            "direction": "long_short",
        },
        {"family": "breakout", "params": {"lookback": 5}, "direction": "sideways"},
        {"family": "breakout", "params": {"lookback": 5, "extra": 1}, "direction": "long_short"},
    ]
    for spec in bad:
        try:
            strategies.normalize_spec(spec)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {spec}")


def test_grid_sizes_and_version() -> None:
    specs = strategies.enumerate_specs()
    assert len(specs) > 1000
    hashes = {strategies.normalize_spec(s)["family"] for s in specs}
    assert hashes == {"sma_cross", "ema_cross", "breakout", "rsi_reversion", "ts_momentum"}
