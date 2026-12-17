from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose

from fbtrap import generators


def test_gaussian_moments_and_determinism() -> None:
    r = np.random.default_rng(0).normal(0.001, 0.02, size=20000)
    a = generators.gaussian_null(r, 2, seed=42)
    b = generators.gaussian_null(r, 2, seed=42)
    assert_allclose(a, b)
    # Sample mean near 0 and std near target within generous explicit tolerance.
    assert abs(np.mean(a)) < 0.002
    assert abs(np.std(a) - np.std(r, ddof=1)) / np.std(r, ddof=1) < 0.05


def test_shuffle_preserves_multiset() -> None:
    r = np.random.default_rng(1).normal(0.0, 0.02, size=500)
    out = generators.shuffle_null(r, 3, seed=7)
    assert out.shape == (3, 500)
    target = np.sort(r - np.mean(r))
    for row in out:
        assert_allclose(np.sort(row), target, rtol=1e-12, atol=1e-15)
        assert abs(np.mean(row)) < 1e-12


def test_stationary_bootstrap_length_and_determinism() -> None:
    r = np.random.default_rng(2).normal(0.0, 0.02, size=300)
    a = generators.stationary_bootstrap_null(r, 2, seed=3, block=10)
    b = generators.stationary_bootstrap_null(r, 2, seed=3, block=10)
    assert a.shape == (2, 300)
    assert_allclose(a, b)
    assert abs(np.mean(a)) < 0.005


def test_returns_to_prices_starts_at_p0() -> None:
    r = np.array([0.1, -0.05, 0.02])
    p = generators.returns_to_prices(r, p0=2.0)
    assert len(p) == 4
    assert p[0] == 2.0
    assert_allclose(np.diff(np.log(p)), r, rtol=1e-12)


def test_generate_null_rejects_unknown_kind() -> None:
    r = np.zeros(10)
    try:
        generators.generate_null("bad", r, 1, 0)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")
