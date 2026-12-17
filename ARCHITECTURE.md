# ARCHITECTURE.md

Technical structure of the Fake Bitcoin Trap. Goals and experiment design are in `DESIGN.md`; the maths is in `docs/math/`.

## 1. System overview

```mermaid
flowchart LR
    DL[data.py: download + load] --> RET[log returns]
    RET --> GEN[generators.py: null worlds]
    RET --> REAL[real in-sample returns]
    GEN --> SEARCH[search.py: grid / random]
    REAL --> SEARCH
    SEARCH --> EVAL[trials.evaluate]
    HARN[harness.py: agent tool] --> EVAL
    EVAL --> BT[backtest.py]
    BT --> STRAT[strategies.py: signals]
    EVAL --> DB[(trials.db: SQLite)]
    DB --> STATS[stats.py: Sharpe, PSR, DSR, N_eff, MC p]
    STATS --> RES[results/*.csv, *.png]
    RES --> EXP[scripts/export_latex.py]
    EXP --> TEX[docs/math/generated/*.tex]
    TEX --> PDF[docs/math/main.pdf]
```

**Central design idea:** there is exactly one door through which a strategy gets scored, `trials.evaluate()`. It runs the backtest *and* writes a row to the trial database. Honest accounting of *N* follows from this structure instead of relying on discipline.

## 2. Data flow for one trial

1. A caller (grid search, random search, or the agent harness) builds a **spec** dict.
2. `evaluate(spec, returns, logger, cost, source)` validates the spec against the family schema.
3. `strategies.signal(spec, prices)` computes the desired position from prices up to each bar.
4. `backtest.run(signal, returns, cost)` shifts the signal by one bar (no look-ahead), applies costs on turnover, and returns per-bar strategy returns.
5. Metrics (Sharpe per bar, annualised Sharpe, skew, kurtosis, turnover, drawdown) are computed.
6. The logger inserts a row, optionally storing the return series for a sampled subset of trials (for N_eff).
7. Metrics are returned to the caller.

## 3. Modules

| Module | Responsibility | Depends on |
|---|---|---|
| `config.py` | Constants: annualisation factor, default cost, grids, holdout length, seeds | none |
| `data.py` | Download Binance monthly kline zips, verify, parse, clean, save parquet; `log_returns`; gap report | `pandas`, `pyarrow`, stdlib |
| `generators.py` | `gaussian_null`, `shuffle_null`, `stationary_bootstrap_null`; `returns_to_prices` | `numpy` |
| `strategies.py` | Family registry, schema validation, `signal(spec, prices)` | `numpy`, `pandas` |
| `backtest.py` | Shift, cost model, per-bar returns, drawdown, turnover | `numpy` |
| `trials.py` | `TrialLogger` (SQLite), `evaluate()`, spec hashing | `backtest`, `strategies`, `stats` |
| `stats.py` | Sharpe, skew/kurtosis wrappers, PSR, expected max Sharpe, DSR, N_eff, MC p-value | `numpy`, `scipy.stats` |
| `search.py` | Grid and random search runners with budgets; best-so-far tracking | `trials` |
| `harness.py` | Agent-facing tool: spec in, metrics out, budget enforcement, in-sample data only | `trials`, `search` |
| `plots.py` | Figures F1-F6 to `results/` | `matplotlib` |
| `cli.py` | `fbtrap` commands | all |

**Dependency rule:** arrows point downward. `stats.py` and `generators.py` know nothing about files or SQLite. `harness.py` is the only module the subject agent is allowed to reach, and it never exposes raw data.

## 4. Key types and conventions

```python
@dataclass(frozen=True)
class Metrics:
    sr_per_bar: float
    sr_annual: float
    skew: float
    kurt: float            # raw (non-excess) kurtosis, as used in the DSR formula
    total_return: float
    max_drawdown: float
    turnover_per_bar: float
    n_bars: int

Spec = dict   # {"family": str, "params": dict, "direction": "long_short" | "long_only"}
```

Conventions:

- **Time index:** hourly bars, UTC. Returns are log returns `r_t = ln(P_t / P_{t-1})`.
- **Position timing:** `position[t] = signal[t-1]`. The first bar has position 0.
- **Cost model:** per-bar cost `c * |position[t] - position[t-1]|`, subtracted from the log return (small-return approximation).
- **Kurtosis:** the DSR formula uses raw kurtosis (normal = 3). Wrapper functions make this explicit to avoid the excess-kurtosis mistake.
- **Sharpe:** per-bar Sharpe `mean/std` with `ddof=1`, risk-free rate 0. Annualise by `sqrt(8760)`.
- **Randomness:** `numpy.random.Generator` from explicit seeds; seeds are stored in result metadata.

## 5. Trial database schema (SQLite)

```sql
CREATE TABLE runs (
  run_id TEXT PRIMARY KEY, created_at TEXT, dataset TEXT, source TEXT,
  seed INTEGER, cost REAL, code_version TEXT, notes TEXT
);
CREATE TABLE trials (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT REFERENCES runs(run_id),
  ts TEXT, family TEXT, params_json TEXT, spec_hash TEXT, is_duplicate INTEGER,
  n_bars INTEGER, sr_per_bar REAL, sr_annual REAL, skew REAL, kurt REAL,
  total_return REAL, max_drawdown REAL, turnover REAL,
  returns_path TEXT              -- optional pointer to stored return series
);
CREATE INDEX idx_trials_run ON trials(run_id);
```

`source` ∈ {`grid`, `random`, `agent`, `manual`}. Duplicates are inserted and flagged, so *N* is never undercounted.

## 6. Experiment layout

```
experiments/
├── exp1_noise_grid.py      # E1: many fake series x full grid -> results/e1_*.csv
├── exp2_agent_noise.py     # E2: runs the subject-agent harness -> results/e2_*.csv, results/agent_runs/
├── exp3_real_dsr.py        # E3: train search, DSR, MC p-value, single holdout evaluation
├── exp4_sensitivity.py     # E4: cost / generator / N_eff ablations
└── prompts/agent_task.md   # versioned subject-agent prompt
```

Every experiment writes plain CSVs (small, committed) plus figures. Naming contract with the LaTeX exporter: any CSV named `results/table_<name>.csv` becomes `docs/math/generated/table_<name>.tex`; any figure in `results/` is referenced by filename from the report.

## 7. Performance notes

- Backtests are vectorised over time; the grid loops over specs. Rough scale: 5,000 specs × ~60k bars × 100 fake series ≈ 3×10^10 bar-evaluations. Plan for it:
  - compute indicators once per parameter and reuse (e.g. one rolling mean per window shared by many crossovers);
  - parallelise across fake series with `multiprocessing`;
  - use `float32` for stored returns;
  - run E1 on 20 series first, then scale up.
- Store full return series only for a random sample of up to 500 trials per run (N_eff estimation).
- Optional accelerators (`numba`, `vectorbt`) can be added later, cross-checked against the reference implementation in tests.

## 8. Testing strategy

| Layer | Tests |
|---|---|
| Data | Parsing fixture of a tiny kline CSV; gap detection; timezone handling |
| Generators | Moments, determinism, shuffle preserves multiset of returns, bootstrap length |
| Backtest | Buy-and-hold equality; **no-look-ahead property test**; cost arithmetic; flat signal gives zero return |
| Strategies | Hand-computed SMA/RSI on short arrays; parameter validation |
| Trials | One row per evaluate; duplicate flagging; stable spec hash; run bookkeeping |
| Stats | Compare Sharpe/skew/kurtosis with SciPy; `expected_max_sharpe(1)=0`; monotonicity of DSR in N and T; N_eff bounds |
| Harness | Budget enforcement; rejects invalid specs; never returns raw data; counts match DB |
| Export | `export_latex.py` turns a fixture CSV into compilable LaTeX |

## 9. CI

GitHub Actions on push/PR: Python 3.10-3.12; install; `ruff`; `mypy --strict src`; `pytest -m "not slow"`; optional job builds `docs/math/main.pdf` from the committed `results/` and uploads it as an artifact. Experiments are not run in CI.

## 10. Reproducibility

- Pin dependencies (`requirements.lock`).
- Store `code_version` (git commit hash) and seeds in `runs`.
- `fbtrap report` regenerates tables and figures from CSVs; `make reproduce` (or a script) reruns E1-E4 from raw data.
- Record the data download date and file checksums in `data/README.md`.

## 11. Decisions log

| # | Decision | Reason |
|---|---|---|
| D1 | Single `evaluate()` door with built-in logging | Trial counting is structural, not a convention |
| D2 | Own NumPy backtester | Learning goal; fewer hidden assumptions; auditable no-look-ahead |
| D3 | De-meaned null worlds | Avoid a trivial drift "edge" |
| D4 | SQLite trial store | Zero-setup, queryable, easy to commit summary exports |
| D5 | CSV → LaTeX exporter with no extra dependencies | Report always reflects the code's latest results |
| D6 | Subject-agent harness enforces budget and in-sample access | Experiment integrity independent of the agent's behaviour |
| D7 | Report both raw N and N_eff | Correlated trials make raw N an overstatement of independent trials |
