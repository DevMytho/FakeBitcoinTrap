# Data notes

- Source: Binance public data archive, spot monthly klines
  (`https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1h/`).
- Symbol / interval: `BTCUSDT`, `1h`.
- Downloaded: 2026-12-17 via `fbtrap download --symbol BTCUSDT --interval 1h
  --start 2019-01 --end 2026-11`.
- Bars: 69,325 hourly bars from 2019-01-01 00:00 UTC to 2026-11-30 23:00 UTC.
- Missing bars: 59, reported in `data/download_report.json`; no bars were filled.
- Checksum: `data/bars.parquet` SHA-256
  `c8217af009466b479845218061d5769546abcc8a3e58d18ceb70ecefd467f064` (parquet is regenerated locally and not committed).
- Holdout: the final 365 days of bars are loaded only by
  `experiments/exp3_real_dsr.py` for the single final evaluation and by tests.
- Terms: respect the Binance public data terms of use; data files stay out of
  git (`data/*` is ignored except this file).
