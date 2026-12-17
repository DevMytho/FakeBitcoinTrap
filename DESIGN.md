# DESIGN.md

Product and experiment design for the Fake Bitcoin Trap. Internal structure is in `ARCHITECTURE.md`; the maths is in `docs/math/`.

## 1. Purpose

Demonstrate, measurably and reproducibly, that **selection bias from multiple testing** produces impressive-looking backtests on data with no signal, and show how the **deflated Sharpe ratio (DSR)** and a Monte Carlo data-snooping test correct for it, including when the searcher is an AI coding agent.

### Goals

- G1. Produce null (no-skill) Bitcoin-like price paths with known properties.
- G2. Show the best-of-*N* effect on noise with a clean, labelled figure.
- G3. Count trials honestly, including those made by an AI agent.
- G4. Apply DSR and a Monte Carlo reality-check p-value to real data, with an untouched holdout.
- G5. Make everything reproducible and exportable to a LaTeX report.

### Non-goals

- Finding or recommending profitable strategies.
- Live trading, order execution, or exchange integration.
- High-frequency or order-book modelling (that is a separate project).
- Handling leverage, funding rates, or portfolio construction.

## 2. Users

| User | Needs |
|---|---|
| Maintainer (learner) | Understand multiple testing, Sharpe statistics, and backtest pitfalls by building them |
| Reviewer / recruiter | A clear question, a clean figure, rigorous statistics, honest conclusions |
| Quant-curious reader | One-page explanation of why most backtests mislead |

## 3. Experiments

### E1: Grid search on noise

- **Data:** 100 fake series per null generator (Gaussian, shuffle, stationary bootstrap), same length as the real in-sample period.
- **Search:** exhaustive grid over all strategy families (about 5,000 configurations).
- **Record:** for each series, best annualised Sharpe among the first *n* trials, for *n* on a log grid (10, 30, 100, ..., all).
- **Output:** curve of mean and 5-95% band of best Sharpe vs *N*, overlaid with the theoretical `E[max]` from the maths report; table by generator.
- **Success:** the empirical curve rises with *N* and tracks theory (allowing for correlation among trials).

### E2: AI agent on noise

- **Data:** one fake series per run, ≥ 10 runs, different seeds.
- **Subject:** an AI coding agent using only the harness tool (see `AGENT.md` §10).
- **Record:** number of calls *N*, best in-sample Sharpe, the strategy it claims, its stated reasoning.
- **Output:** histogram of *N* per run; best Sharpe vs *N* with the E1 curve for comparison; DSR of each run's winner (should be unimpressive).
- **Key message:** the agent's apparent skill is explained by how many ideas it tried; the "secretly tried" count is made visible.

### E3: Real data

- **Split:** train = all real data except the final 12 months; holdout = final 12 months.
- **Search:** same grid (and optionally an agent run) on train data only.
- **Statistics for the winner:** annualised Sharpe, skew, kurtosis, *N*, N_eff, expected max Sharpe from luck, **DSR**, Monte Carlo p-value from the E1 null distribution of the best Sharpe.
- **Holdout:** evaluate the single winner once, report its Sharpe with a confidence interval, and state the result whichever way it falls.
- **Success criterion is honesty, not profit:** a clear statement of whether the winner survives luck-adjustment.

### E4: Sensitivity

- Transaction cost: 0, 5, 10, 20 bps.
- Null generator: Gaussian vs shuffle vs bootstrap (does fat-tail structure matter?).
- Effective vs raw number of trials in DSR.
- Bar frequency: 1h vs 4h (optional).

## 4. Data and null worlds

| Item | Choice | Reason |
|---|---|---|
| Asset | BTCUSDT spot | Longest, most liquid public history |
| Frequency | 1 hour | Enough bars for stable statistics |
| Source | Binance public data archive | Free, reproducible; check terms of use and record in `data/README.md` |
| Returns | Log returns, close-to-close | Additive over time |
| Annualisation | 8,760 bars/year | 24 × 365 (crypto trades continuously) |
| Gaussian null | `N(0, sigma_hat^2)`, mean forced to 0 | A nonzero drift would let long-biased strategies "win" for a trivial reason |
| Shuffle null | Random permutation of de-meaned real returns | Keeps fat tails, destroys temporal structure |
| Bootstrap null | Stationary bootstrap, mean block length 24 | Keeps short-range dependence such as volatility clustering |

## 5. Strategy library (search space)

All strategies output a position in {-1, 0, +1} (long, flat, short), computed from prices up to bar `t-1`.

| Family | Parameters | Approx. configs |
|---|---|---|
| SMA crossover | fast ∈ [5, 100], slow ∈ [20, 500], fast < slow | ~1,500 |
| EMA crossover | same ranges | ~1,500 |
| Breakout (Donchian) | lookback ∈ [10, 400] | ~100 |
| RSI mean reversion | period ∈ [5, 50], lower ∈ [10, 40], upper ∈ [60, 90] | ~1,000 |
| Time-series momentum | lookback ∈ [5, 500], threshold ∈ {0, small} | ~600 |
| Long-only / long-short variant | flag on each | ×2 |

Exact grids live in `config.py` and are versioned so *N* is reproducible. Adding a family changes *N* and must be recorded in the report.

## 6. Interfaces

### 6.1 Library

```python
load_bars(path) -> pd.DataFrame                     # UTC index, OHLCV
log_returns(close) -> np.ndarray

generate_null(kind, returns, n_series, seed, **kw) -> np.ndarray   # shape (n_series, T) of returns
returns_to_prices(returns, p0=1.0) -> np.ndarray

evaluate(spec: dict, returns: np.ndarray, logger: TrialLogger,
         cost: float = 0.001, source: str = "grid") -> Metrics   # the ONLY way to score a strategy

sharpe(r) -> float
psr(sr_hat, sr_star, T, skew, kurt) -> float
expected_max_sharpe(n_trials, var_sr) -> float
dsr(sr_hat, n_trials, var_sr, T, skew, kurt) -> float
effective_trials(returns_matrix) -> float
mc_pvalue(observed_best, null_bests) -> float
```

### 6.2 CLI

```
fbtrap download   --symbol BTCUSDT --interval 1h --start YYYY-MM --end YYYY-MM
fbtrap make-fakes --kind {gaussian,shuffle,sbootstrap} --n 100 --seed 0 [--block 24]
fbtrap search     --data {real|fake:<kind>:<i>} --family F|all --budget N --seed S [--cost 0.001]
fbtrap backtest   --spec spec.json            # harness tool for the subject agent (in-sample only)
fbtrap dsr        --run-id RUN [--holdout]    # prints N, T, SR, E[max], DSR, p-value
fbtrap report                                  # export CSV -> LaTeX and build PDF
```

Errors are one readable line; exit codes `0` ok, `2` bad arguments, `3` data/IO error, `4` budget exhausted (harness).

### 6.3 Strategy spec (agent-facing)

```json
{"family": "sma_cross", "params": {"fast": 10, "slow": 50}, "direction": "long_short"}
```

The harness validates the spec against the family schema and returns:

```json
{"annualised_sharpe": 1.23, "total_return": 0.84, "max_drawdown": -0.31,
 "turnover_per_bar": 0.004, "n_bars": 52560, "trials_used": 37, "trials_left": 463}
```

The harness reports `trials_used` back to the agent so the counting is transparent.

## 7. Figures and tables for the report

| ID | Figure/table | Source |
|---|---|---|
| F1 | Real vs fake price paths (same volatility) | `exp1` |
| F2 | Best Sharpe vs *N* on noise, with theory curve | `exp1` |
| F3 | Distribution of best Sharpe at fixed *N*, per generator | `exp1` |
| F4 | Agent runs: *N* per run, best Sharpe vs *N* | `exp2` |
| F5 | Real-data winner: Sharpe vs luck threshold `E[max]` | `exp3` |
| F6 | Sensitivity to cost and generator | `exp4` |
| T1 | Summary table of settings × (N, best Sharpe, E[max], DSR) | all |

All are generated to `results/` and picked up by `scripts/export_latex.py`.

## 8. Quality bar

- Look-ahead property test passes.
- `trials` row count equals evaluate-call count in every experiment (tested).
- E1 reproducible from fixed seeds on a clean checkout.
- Every reported Sharpe is accompanied by *N*, *T*, and `E[max]`.
- Report builds with no undefined references.

## 9. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Trials are correlated, so raw *N* overstates independent trials | Report both raw *N* and N_eff; show DSR under both |
| Adaptive agent search hides true degrees of freedom | State logged *N* as a lower bound; run multiple agent runs |
| Agent accesses data outside the harness | Clean working directory/container; document residual risk |
| Overfitting the holdout by repeated peeking | Single-use holdout, logged, with the evaluation script as the only access path |
| Gaussian null misses fat tails or volatility clustering | Use shuffle and bootstrap nulls too; compare |
| Data gaps or exchange anomalies | Report gaps; do not impute silently |
| Misreading results as trading advice | Disclaimer; neutral wording rules in `AGENT.md` |

## 10. Milestones (about 3-4 weeks part-time)

| Week | Stages |
|---|---|
| 1 | 0-3: setup, data, generators, backtester |
| 2 | 4-6: trial logger, statistics, E1 |
| 3 | 7-8: harness, E2, E3, E4 |
| 4 | 9: report, README polish, buffer |

Works alongside exam preparation: Stages 0-6 already form a complete, publishable "v0.1" (the noise experiment plus the statistics), with the agent and real-data experiments as v0.2.
