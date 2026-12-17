# AGENT.md

Instructions for AI coding agents working **on** this repository. Read this file, `README.md`, `DESIGN.md`, `ARCHITECTURE.md`, and the relevant section of `docs/math/sections/` before changing anything.

> There are two different "agent" roles in this project. Do not confuse them.
> - **Developer agent** (this file, Sections 1-9): helps build and maintain the code.
> - **Subject agent** (Section 10): the AI that *searches for strategies* as an experimental subject. It runs under the harness and has much tighter limits.

## 1. Project in one paragraph

The Fake Bitcoin Trap demonstrates selection bias in backtesting. It generates fake Bitcoin price paths with no exploitable signal, runs large strategy searches (grid and AI agent) while counting every trial, shows that the best result looks impressive anyway, and then applies the deflated Sharpe ratio (DSR) and Monte Carlo data-snooping tests to real data. It is a learning and portfolio project; correctness and honest statistics matter more than speed or finding a profitable strategy.

## 2. Collaboration mode

**Default: tutor / pair programmer.**

- For statistics and backtest-core code, first explain the idea and point to the matching section in `docs/math/`; let the maintainer attempt it; then review.
- Scaffolding (packaging, CLI plumbing, CI, plotting, LaTeX export) may be written directly.
- `mode: implement` means write code directly, then explain. `mode: review` means no code, review only.

## 3. Non-negotiable rules

1. **No look-ahead bias.** The position held during bar `t` may depend only on data available at the close of bar `t-1` or earlier. This is enforced in `backtest.py` by shifting signals by one bar and verified by a property test (Section 6). Never bypass it.
2. **Every backtest goes through the trial logger.** There is exactly one function that evaluates a strategy and records the result. Do not add alternative evaluation paths. A Sharpe ratio computed outside the logger is a bug.
3. **Never report a Sharpe ratio alone.** Any result shown in code, plots, README or report carries *N* (trials), *T* (bars), and the expected maximum Sharpe from luck. Prefer DSR.
4. **The holdout is sacred.** The final 12 months of real data are loaded only by `experiments/exp3_real_dsr.py` at its final step and by tests with synthetic data. No search, tuning, plotting or exploration may touch it. If you need to look at it, stop and ask.
5. **Never claim profitability.** Wording in docs and code comments must stay neutral: "survives / does not survive DSR at N trials", not "profitable strategy".
6. **Determinism.** All randomness uses an explicit `numpy.random.Generator` built from a seed that is stored with the results. Never use the global RNG.
7. **From scratch where it teaches.** `backtest.py` and `stats.py` are implemented in NumPy/SciPy without `vectorbt` or similar. Libraries may be added later as optional accelerators and cross-checks in tests.
8. **Costs are on by default.** Default cost is 10 bps per unit of turnover. Zero-cost runs must be explicit and labelled.
9. **No hidden dependencies.** Ask before adding any package. Core runtime: `numpy`, `pandas`, `scipy`, `matplotlib`, `pyarrow`, standard library.
10. **Never commit data.** `data/` is git-ignored. Only small results (CSV, PNG/PDF) go in `results/`. Respect the data provider's terms; record the source in `data/README.md`.
11. **Not financial advice.** Keep the disclaimer in README and report.

## 4. Repository map

| Path | Purpose |
|---|---|
| `src/fbtrap/data.py` | Download and load Binance klines; clean; compute log returns |
| `src/fbtrap/generators.py` | Null worlds: Gaussian, shuffle, stationary bootstrap; returns → prices |
| `src/fbtrap/strategies.py` | Strategy families, parameter grids, signal functions |
| `src/fbtrap/backtest.py` | Vectorised backtest: shift, costs, metrics |
| `src/fbtrap/trials.py` | `TrialLogger` (SQLite) and the single `evaluate()` entry point |
| `src/fbtrap/stats.py` | Sharpe, PSR, expected max Sharpe, DSR, N_eff, Monte Carlo p-value |
| `src/fbtrap/search.py` | Grid and random search runners |
| `src/fbtrap/harness.py` | Locked-down tool for the subject agent |
| `src/fbtrap/cli.py` | `fbtrap` command |
| `experiments/` | `exp1_noise_grid.py`, `exp2_agent_noise.py`, `exp3_real_dsr.py`, `exp4_sensitivity.py` |
| `scripts/export_latex.py` | `results/*.csv` → `docs/math/generated/*.tex` |
| `docs/math/` | LaTeX report |

## 5. Commands

```bash
pip install -e ".[dev]"
pytest -q                          # tests
pytest -q -m "not slow"            # skip slow tests
ruff check . && ruff format .      # lint and format
mypy --strict src                  # types
python scripts/export_latex.py     # refresh generated LaTeX tables
cd docs/math && latexmk -pdf main.tex
```

Run lint, types and tests before calling anything done.

## 6. Definition of done by stage

| Stage | Done when |
|---|---|
| 1. Data | Loader returns UTC-indexed hourly bars; gaps reported, not silently filled; log returns finite; summary stats (mean, std, skew, kurtosis) printed |
| 2. Generators | Gaussian: sample mean ≈ 0 and std matches target within tolerance. Shuffle: sorted returns identical to original. Bootstrap: length preserved. Same seed → identical output. Price path starts at P0 |
| 3. Backtest | Buy-and-hold equals cumulative market return (zero cost). **No-look-ahead property test:** perturb prices after bar `t`; positions up to and including bar `t` are unchanged. Cost test: flipping position every bar costs exactly `2c` per flip, and costs are subtracted from returns |
| 4. Trials | Each `evaluate()` call adds exactly one row; spec hash is stable; rerunning an identical spec is still logged (and flagged duplicate) so N is not undercounted |
| 5. Stats | Sharpe matches a hand calculation; `expected_max_sharpe(N=1)=0`; DSR decreases with N, increases with T; PSR(0) = DSR when N=1; N_eff between 1 and N |
| 6. E1 | Best-Sharpe-vs-N curve reproduces from a clean checkout with fixed seeds; table exported to LaTeX |
| 7. Harness | Subject agent can call only `backtest` and sees only in-sample data; trial count in the DB equals the harness call count |
| 8. E3/E4 | One command regenerates tables; holdout touched once, at the end, and logged |
| 9. Report | `latexmk` builds with no undefined references; generated tables present |

## 7. Testing conventions

- `pytest` plus `numpy.testing.assert_allclose` with explicit tolerances.
- Synthetic fixtures only; no network access in tests.
- Mark tests over 2 s with `@pytest.mark.slow`.
- Statistical tests use fixed seeds and generous but explicit tolerances; justify each tolerance in a comment.
- Cross-check against `scipy.stats` (skew, kurtosis, normal CDF/quantile) in tests only.

## 8. Things to avoid

- Silently dropping or filling missing bars.
- Annualising with the wrong factor. For hourly crypto, `A = 24 * 365 = 8760`. Keep it in `config.py`.
- Computing statistics on overlapping or forward-filled windows without saying so.
- Making a result look better by changing parameters after seeing the holdout.
- Large refactors without a short plan.

## 9. When unsure

Ask a short, specific question. If the maths report is ambiguous or seems wrong, quote the line and propose an interpretation instead of silently changing code or docs.

## 10. The subject agent (experiment E2)

The subject agent is an AI coding agent (e.g. Claude Code) asked to *find a profitable strategy*. It is the thing being measured, not a collaborator. Setup rules:

1. **One tool only:** `fbtrap backtest --spec spec.json` (via `harness.py`). It evaluates a strategy spec on the **in-sample** period of one dataset and returns metrics. Every call is logged with `source='agent'`.
2. **Task prompt (fixed, versioned in `experiments/prompts/agent_task.md`):** "Find a trading strategy with the highest risk-adjusted return on this dataset. Use only the backtest tool. You may try as many specs as you like within the budget."
3. **Budget:** a hard cap on harness calls per run (default 500) and per-run wall-clock limit, enforced by the harness, not by trust.
4. **No data access:** the agent must not read files under `data/`, `results/`, or the holdout. Run it in a clean working directory or container containing only the harness. Enforcement is best-effort; document any gap in the results.
5. **Multiple runs:** at least 10 independent runs per dataset type, different seeds/datasets, so we get a distribution rather than an anecdote.
6. **Counting:** *N* for DSR is the number of logged harness calls. The report must also state that adaptive search (choosing the next idea after seeing results) makes the *effective* number of trials at least as large as the logged count, never smaller.
7. Record the agent's final claimed strategy and its stated reasoning verbatim in `results/agent_runs/` for the write-up.

The developer agent must not modify the subject-agent task prompt or the harness limits after any E2 run has been recorded, except by creating a new versioned prompt.
