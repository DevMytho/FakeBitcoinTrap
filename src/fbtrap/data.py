"""Download and load Binance BTCUSDT klines; clean; compute log returns."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

BINANCE_URL = (
    "https://data.binance.vision/data/spot/monthly/klines/"
    "{symbol}/{interval}/{symbol}-{interval}-{year:04d}-{month:02d}.zip"
)

KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades",
    "taker_buy_base",
    "taker_buy_quote",
    "ignore",
]


def _month_range(start: str, end: str) -> list[tuple[int, int]]:
    """Return inclusive (year, month) pairs from 'YYYY-MM' to 'YYYY-MM'."""
    sy, sm = (int(p) for p in start.split("-"))
    ey, em = (int(p) for p in end.split("-"))
    if (sy, sm) > (ey, em):
        raise ValueError(f"start {start} is after end {end}")
    months: list[tuple[int, int]] = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        months.append((y, m))
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return months


def _parse_klines(raw: bytes) -> pd.DataFrame:
    """Parse one kline CSV (with or without a header row)."""
    df = pd.read_csv(io.BytesIO(raw), header=None)
    if len(df) == 0:
        return pd.DataFrame(columns=KLINE_COLUMNS)
    # Some archive files carry a header row; drop it if the first cell is text.
    first = str(df.iloc[0, 0])
    if not first.replace(".", "", 1).lstrip("-").isdigit():
        df = df.iloc[1:].reset_index(drop=True)
    df = df.iloc[:, : len(KLINE_COLUMNS)]
    df.columns = KLINE_COLUMNS
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    ts = pd.to_numeric(df["open_time"], errors="coerce")
    # Binance switched between milliseconds and microseconds.
    unit = "us" if float(ts.max()) > 1e15 else "ms"
    df["open_time"] = pd.to_datetime(ts, unit=unit, utc=True)
    df = df.set_index("open_time").sort_index()
    return df[["open", "high", "low", "close", "volume"]]


def download_month(
    symbol: str,
    interval: str,
    year: int,
    month: int,
    raw_dir: Path,
) -> pd.DataFrame:
    """Download and parse one monthly kline archive, caching the zip file."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    name = f"{symbol}-{interval}-{year:04d}-{month:02d}.zip"
    path = raw_dir / name
    if not path.exists():
        url = BINANCE_URL.format(symbol=symbol, interval=interval, year=year, month=month)
        with urllib.request.urlopen(url, timeout=60) as resp:
            path.write_bytes(resp.read())
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not names:
            raise ValueError(f"{path}: no CSV inside archive")
        raw = zf.read(names[0])
    return _parse_klines(raw)


def clean_bars(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Return cleaned bars and a gap report. Missing bars are never filled."""
    out = df.copy()
    out = out[~out.index.duplicated(keep="first")].sort_index()
    out = out.dropna(subset=["open", "high", "low", "close"])
    out = out[(out[["open", "high", "low", "close"]] > 0).all(axis=1)]
    if len(out) > 1:
        deltas = out.index.to_series().diff().dropna()
        step = deltas.min()
        expected = int((out.index[-1] - out.index[0]) / step) + 1
        missing = expected - len(out)
        gaps = []
        for ts, delta in deltas[deltas > step].items():
            gaps.append(
                {
                    "before": str(ts - delta),
                    "after": str(ts),
                    "missing_bars": int(round(delta / step)) - 1,
                }
            )
        report: dict[str, object] = {
            "n_bars": int(len(out)),
            "start": str(out.index[0]),
            "end": str(out.index[-1]),
            "missing_bars": int(missing),
            "gaps": gaps,
        }
    else:
        report = {"n_bars": int(len(out)), "missing_bars": 0, "gaps": []}
    return out, report


def download_bars(
    symbol: str = "BTCUSDT",
    interval: str = "1h",
    start: str = "2019-01",
    end: str = "2026-11",
    raw_dir: Path | str = "data/raw",
    out_path: Path | str | None = "data/bars.parquet",
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Download monthly archives, clean, save parquet, and return bars + report."""
    raw_dir = Path(raw_dir)
    frames = []
    for year, month in _month_range(start, end):
        frames.append(download_month(symbol, interval, year, month, raw_dir))
    bars, report = clean_bars(pd.concat(frames))
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        bars.to_parquet(out)
    return bars, report


def load_bars(path: Path | str) -> pd.DataFrame:
    """Load UTC-indexed OHLCV bars from parquet or CSV."""
    path = Path(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
        time_col = "open_time" if "open_time" in df.columns else df.columns[0]
        df[time_col] = pd.to_datetime(df[time_col], utc=True)
        df = df.set_index(time_col)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(f"{path}: index is not a DatetimeIndex")
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    return df.sort_index()


def log_returns(close: pd.Series | np.ndarray) -> np.ndarray:
    """Close-to-close log returns, finite only."""
    values = np.asarray(close, dtype=float)
    r = np.diff(np.log(values))
    return r[np.isfinite(r)]


def summary_stats(returns: np.ndarray) -> dict[str, float]:
    """Mean, std, skew and raw kurtosis of returns."""
    from scipy import stats as sps

    r = np.asarray(returns, dtype=float)
    return {
        "n": float(len(r)),
        "mean": float(np.mean(r)),
        "std": float(np.std(r, ddof=1)),
        "skew": float(sps.skew(r, bias=False)),
        "kurtosis": float(sps.kurtosis(r, fisher=False, bias=False)),
    }


def train_holdout_split(
    bars: pd.DataFrame, holdout_days: int = 365
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split bars into train (all but final holdout_days) and holdout."""
    if bars.empty:
        raise ValueError("bars are empty")
    cutoff = bars.index[-1] - pd.Timedelta(days=holdout_days)
    train = bars[bars.index <= cutoff]
    holdout = bars[bars.index > cutoff]
    if train.empty or holdout.empty:
        raise ValueError("split produced an empty train or holdout set")
    return train, holdout
