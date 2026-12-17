from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose

from fbtrap import backtest, generators, strategies


def test_buy_and_hold_equals_market_return_zero_cost() -> None:
    r = np.array([0.01, -0.02, 0.03, 0.005, -0.01])
    sig = np.ones_like(r)
    res = backtest.run(sig, r, cost=0.0)
    # position[0] is flat by construction; from bar 2 onward hold the market.
    assert res.position[0] == 0.0
    assert_allclose(res.returns[0], 0.0)
    assert_allclose(res.returns[1:], r[1:], rtol=1e-12)
    assert_allclose(np.exp(np.sum(res.returns)), np.exp(np.sum(r[1:])), rtol=1e-12)


def test_no_look_ahead_property() -> None:
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, size=600)
    prices = generators.returns_to_prices(r)
    spec = {"family": "sma_cross", "params": {"fast": 5, "slow": 20}, "direction": "long_short"}
    base_sig = strategies.signal(spec, prices)
    base_pos = backtest.positions_from_signal(base_sig)
    k = 300  # 1-based bar index
    perturbed = prices.copy()
    perturbed[k + 1 :] *= 1.5
    new_sig = strategies.signal(spec, perturbed)
    new_pos = backtest.positions_from_signal(new_sig)
    # Signal through bar k (indices < k) and positions through bar k+1
    # (indices <= k) depend only on prices at or before bar k.
    assert_allclose(new_sig[:k], base_sig[:k], rtol=0, atol=0)
    assert_allclose(new_pos[: k + 1], base_pos[: k + 1], rtol=0, atol=0)


def test_cost_of_flipping_every_bar() -> None:
    r = np.zeros(6)
    sig = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    c = 0.001
    res = backtest.run(sig, r, cost=c)
    # Bar 1 is flat; bar 2 enters (turnover 1); later bars flip (turnover 2).
    assert_allclose(res.turnover[0], 0.0)
    assert_allclose(res.turnover[1], 1.0)
    assert_allclose(res.turnover[2:], 2.0)
    assert_allclose(res.returns[0], 0.0)
    assert_allclose(res.returns[1], -c)
    assert_allclose(res.returns[2:], -2.0 * c)


def test_flat_signal_gives_zero_returns() -> None:
    r = np.array([0.01, -0.02, 0.03])
    res = backtest.run(np.zeros(3), r, cost=0.001)
    assert_allclose(res.returns, 0.0)
    assert_allclose(res.turnover, 0.0)


def test_drawdown_sign() -> None:
    r = np.array([0.1, -0.5, 0.1])
    dd = backtest.drawdown(r)
    assert dd <= 0.0
    assert_allclose(dd, np.exp(-0.5) - 1.0, rtol=1e-12)
