from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

from fbtrap import data


def _csv(rows: list[str]) -> bytes:
    return ("\n".join(rows) + "\n").encode()


def test_parse_klines_without_header() -> None:
    raw = _csv(
        [
            "1704067200000,1,2,0.5,1.5,10,1704070799999,15,3,5,7,0",
            "1704070800000,1.5,2,1,1.8,12,1704074399999,20,4,6,8,0",
        ]
    )
    df = data._parse_klines(raw)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert len(df) == 2
    assert str(df.index.tz) == "UTC"
    assert_allclose(df["close"].to_numpy(), [1.5, 1.8])


def test_parse_klines_with_header() -> None:
    raw = _csv(
        [
            "open_time,open,high,low,close,volume,close_time,quote_volume,"
            "trades,taker_buy_base,taker_buy_quote,ignore",
            "1704067200000,1,2,0.5,1.5,10,1704070799999,15,3,5,7,0",
        ]
    )
    df = data._parse_klines(raw)
    assert len(df) == 1
    assert float(df["close"].iloc[0]) == 1.5


def test_clean_bars_reports_gap_not_filled() -> None:
    idx = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 04:00"], utc=True)
    df = pd.DataFrame(
        {"open": 1.0, "high": 1.0, "low": 1.0, "close": [1.0, 1.1, 1.2], "volume": 1.0},
        index=idx,
    )
    clean, report = data.clean_bars(df)
    assert len(clean) == 3
    assert report["missing_bars"] == 2
    assert len(report["gaps"]) == 1
    assert report["gaps"][0]["missing_bars"] == 2


def test_log_returns_and_split() -> None:
    close = pd.Series([100.0, 110.0, 99.0])
    r = data.log_returns(close)
    assert_allclose(r, [np.log(1.1), np.log(0.9)], rtol=1e-12)

    idx = pd.date_range("2024-01-01", periods=400, freq="h", tz="UTC")
    bars = pd.DataFrame(
        {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}, index=idx
    )
    train, holdout = data.train_holdout_split(bars, holdout_days=10)
    assert len(train) > 0 and len(holdout) > 0
    assert train.index[-1] < holdout.index[0]
    assert (holdout.index[-1] - holdout.index[0]) <= pd.Timedelta(days=10)
