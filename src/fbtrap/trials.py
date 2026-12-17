"""Single evaluation door: backtest + metrics + SQLite trial log."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import subprocess
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from . import backtest, stats
from .config import A_BARS_PER_YEAR, DEFAULT_COST
from .generators import returns_to_prices
from .strategies import normalize_spec, signal

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY,
  created_at TEXT,
  dataset TEXT,
  source TEXT,
  seed INTEGER,
  cost REAL,
  code_version TEXT,
  notes TEXT
);
CREATE TABLE IF NOT EXISTS trials (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT REFERENCES runs(run_id),
  ts TEXT,
  family TEXT,
  params_json TEXT,
  spec_hash TEXT,
  is_duplicate INTEGER,
  n_bars INTEGER,
  sr_per_bar REAL,
  sr_annual REAL,
  skew REAL,
  kurt REAL,
  total_return REAL,
  max_drawdown REAL,
  turnover REAL,
  returns_path TEXT
);
CREATE INDEX IF NOT EXISTS idx_trials_run ON trials(run_id);
"""


def code_version() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except OSError:
        pass
    return "unknown"


def spec_hash(spec: dict[str, Any]) -> str:
    """Stable hash of the normalised spec."""
    norm = normalize_spec(spec)
    payload = json.dumps(norm, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Metrics:
    sr_per_bar: float
    sr_annual: float
    skew: float
    kurt: float
    total_return: float
    max_drawdown: float
    turnover_per_bar: float
    n_bars: int


class TrialLogger:
    """SQLite trial store. Every evaluated spec adds one row."""

    def __init__(
        self,
        db_path: Path | str,
        run_id: str | None = None,
        dataset: str = "",
        source: str = "grid",
        seed: int = 0,
        cost: float = DEFAULT_COST,
        notes: str = "",
        max_stored_returns: int = 0,
        returns_dir: Path | str = "data/trial_returns",
        planned_total: int | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.dataset = dataset
        self.source = source
        self.seed = int(seed)
        self.cost = float(cost)
        self.notes = notes
        self.max_stored_returns = int(max_stored_returns)
        self.returns_dir = Path(returns_dir)
        self.planned_total = planned_total
        self._conn = sqlite3.connect(self.db_path)
        self._conn.executescript(SCHEMA)
        self._ensure_run()
        self._trial_count = self._count_trials()

    def flush(self) -> None:
        self._conn.commit()

    def close(self) -> None:
        self._conn.commit()
        self._conn.close()

    def __enter__(self) -> TrialLogger:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _ensure_run(self) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO runs "
            "(run_id, created_at, dataset, source, seed, cost, code_version, notes) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                self.run_id,
                datetime.now(timezone.utc).isoformat(),
                self.dataset,
                self.source,
                self.seed,
                self.cost,
                code_version(),
                self.notes,
            ),
        )
        self._conn.commit()

    def _count_trials(self) -> int:
        cur = self._conn.execute("SELECT COUNT(*) FROM trials WHERE run_id = ?", (self.run_id,))
        return int(cur.fetchone()[0])

    @property
    def trial_count(self) -> int:
        return self._trial_count

    def _store_returns(self, trial_id: int, returns: np.ndarray, index: int) -> str | None:
        if self.max_stored_returns <= 0:
            return None
        if self.planned_total and self.planned_total > self.max_stored_returns:
            stride = math.ceil(self.planned_total / self.max_stored_returns)
            if index % stride != 0:
                return None
        elif index > self.max_stored_returns:
            return None
        run_dir = self.returns_dir / self.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / f"{trial_id}.npy"
        np.save(path, np.asarray(returns, dtype=np.float32))
        return str(path)

    def _insert(
        self,
        norm: dict[str, Any],
        shash: str,
        metrics: Metrics,
        returns_path: str | None,
    ) -> None:
        dup = (
            self._conn.execute(
                "SELECT 1 FROM trials WHERE run_id = ? AND spec_hash = ? LIMIT 1",
                (self.run_id, shash),
            ).fetchone()
            is not None
        )
        self._conn.execute(
            "INSERT INTO trials (run_id, ts, family, params_json, spec_hash, "
            "is_duplicate, n_bars, sr_per_bar, sr_annual, skew, kurt, "
            "total_return, max_drawdown, turnover, returns_path) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                self.run_id,
                datetime.now(timezone.utc).isoformat(),
                norm["family"],
                json.dumps(
                    {"params": norm["params"], "direction": norm["direction"]},
                    sort_keys=True,
                ),
                shash,
                1 if dup else 0,
                metrics.n_bars,
                metrics.sr_per_bar,
                metrics.sr_annual,
                metrics.skew,
                metrics.kurt,
                metrics.total_return,
                metrics.max_drawdown,
                metrics.turnover_per_bar,
                returns_path,
            ),
        )

    def evaluate(
        self,
        spec: dict[str, Any],
        returns: np.ndarray,
        cost: float | None = None,
        source: str | None = None,
    ) -> Metrics:
        """Validate, backtest, compute metrics, and log one trial row."""
        norm = normalize_spec(spec)
        r = np.asarray(returns, dtype=float)
        if r.ndim != 1 or len(r) < 2:
            raise ValueError("returns must be a 1-D array with at least 2 bars")
        use_cost = self.cost if cost is None else float(cost)
        _ = source if source is not None else self.source

        prices = returns_to_prices(r)
        sig = signal(norm, prices)
        res = backtest.run(sig, r, cost=use_cost)
        sr_bar = stats.sharpe(res.returns)
        sr_ann = sr_bar * math.sqrt(A_BARS_PER_YEAR)
        metrics = Metrics(
            sr_per_bar=float(sr_bar),
            sr_annual=float(sr_ann),
            skew=stats.skewness(res.returns),
            kurt=stats.kurtosis(res.returns),
            total_return=backtest.total_return(res.returns),
            max_drawdown=backtest.drawdown(res.returns),
            turnover_per_bar=backtest.turnover_per_bar(res.turnover),
            n_bars=int(len(r)),
        )
        self._trial_count += 1
        shash = spec_hash(norm)
        # Reserve an id for the return path; insert first, then update path.
        self._insert(norm, shash, metrics, None)
        trial_id = self._conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        path = self._store_returns(trial_id, res.returns, self._trial_count)
        if path is not None:
            self._conn.execute(
                "UPDATE trials SET returns_path = ? WHERE id = ?",
                (path, trial_id),
            )
        return metrics

    def trials_frame(self) -> Any:
        """Return all trials of this run as a pandas DataFrame."""
        import pandas as pd

        return pd.read_sql_query(
            "SELECT * FROM trials WHERE run_id = ? ORDER BY id",
            self._conn,
            params=(self.run_id,),
        )

    def stored_returns_matrix(self) -> np.ndarray:
        """Load stored strategy return series for this run, shape (k, T)."""
        rows = self._conn.execute(
            "SELECT returns_path FROM trials WHERE run_id = ? "
            "AND returns_path IS NOT NULL ORDER BY id",
            (self.run_id,),
        ).fetchall()
        series = []
        for (path,) in rows:
            arr = np.load(path)
            series.append(np.asarray(arr, dtype=float))
        if not series:
            return np.empty((0, 0))
        return np.vstack(series)


def evaluate(
    spec: dict[str, Any],
    returns: np.ndarray,
    logger: TrialLogger,
    cost: float = DEFAULT_COST,
    source: str = "grid",
) -> Metrics:
    """The ONLY way to score a strategy: backtest and record one trial row."""
    return logger.evaluate(spec, returns, cost=cost, source=source)


def metrics_to_dict(m: Metrics) -> dict[str, float | int]:
    return asdict(m)
