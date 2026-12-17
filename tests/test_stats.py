from __future__ import annotations

import math

import numpy as np
from numpy.testing import assert_allclose
from scipy import stats as sps

from fbtrap import stats


def test_sharpe_hand_calculation() -> None:
    r = np.array([0.01, 0.02, -0.01, 0.04])
    expected = np.mean(r) / np.std(r, ddof=1)
    assert_allclose(stats.sharpe(r), expected, rtol=1e-12)
    assert math.isnan(stats.sharpe(np.zeros(10)))


def test_skew_kurtosis_match_scipy() -> None:
    r = np.random.default_rng(0).normal(0, 0.01, size=500)
    assert_allclose(stats.skewness(r), sps.skew(r, bias=False), rtol=1e-12)
    assert_allclose(stats.kurtosis(r), sps.kurtosis(r, fisher=False, bias=False), rtol=1e-12)


def test_expected_max_properties() -> None:
    assert stats.expected_max_sharpe(1, 1.0) == 0.0
    sr0_10 = stats.expected_max_sharpe(10, 1.0)
    sr0_100 = stats.expected_max_sharpe(100, 1.0)
    sr0_1000 = stats.expected_max_sharpe(1000, 1.0)
    # Table in docs/math section 4 (generous explicit tolerance).
    assert abs(sr0_10 - 1.58) < 0.05
    assert abs(sr0_100 - 2.53) < 0.05
    assert abs(sr0_1000 - 3.26) < 0.05
    assert sr0_10 < sr0_100 < sr0_1000


def test_dsr_monotonicity_and_psr_link() -> None:
    sr_hat = 4.0 / math.sqrt(8760)  # per-bar equivalent of ann Sharpe 4.0
    var_sr = 1.0 / 8760
    d_low_n = stats.dsr(sr_hat, 10, var_sr, 8760, 0.0, 3.0)
    d_high_n = stats.dsr(sr_hat, 1000, var_sr, 8760, 0.0, 3.0)
    assert d_high_n < d_low_n
    d_short = stats.dsr(sr_hat, 100, var_sr, 1000, 0.0, 3.0)
    d_long = stats.dsr(sr_hat, 100, var_sr, 20000, 0.0, 3.0)
    assert d_long > d_short
    # PSR(0) equals DSR when N = 1.
    assert_allclose(
        stats.psr(sr_hat, 0.0, 8760, 0.0, 3.0),
        stats.dsr(sr_hat, 1, var_sr, 8760, 0.0, 3.0),
        rtol=1e-12,
    )


def test_effective_trials_bounds() -> None:
    rng = np.random.default_rng(0)
    ident = rng.normal(size=(5, 2000))
    # Independent rows: finite-sample correlation noise gives ~5 within 0.01.
    assert_allclose(stats.effective_trials(ident), 5.0, atol=1e-2)
    same = np.vstack([ident[0]] * 5)
    assert_allclose(stats.effective_trials(same), 1.0, atol=1e-6)
    mixed = rng.normal(size=(10, 2000))
    n_eff = stats.effective_trials(mixed)
    assert 1.0 <= n_eff <= 10.0


def test_mc_pvalue() -> None:
    null = np.array([1.0, 2.0, 3.0, 4.0])
    assert_allclose(stats.mc_pvalue(5.0, null), 1.0 / 5.0)
    assert_allclose(stats.mc_pvalue(0.0, null), 5.0 / 5.0)
    assert_allclose(stats.mc_pvalue(2.0, null), 4.0 / 5.0)
