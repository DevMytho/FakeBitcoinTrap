# The Fake Bitcoin Trap

**How many trading ideas did you secretly try, and does your best one survive that question?**

If you test enough strategies, some will look brilliant by pure luck. This project makes that visible:

1. Generate **fake Bitcoin prices made of pure noise**, where no strategy can have real skill by construction.
2. Let a search (first a grid, then an **AI coding agent**) hunt for profitable strategies on them, and **count every idea it tries**.
3. Show that the "best" strategy still looks great, which is luck dressed up as skill.
4. Run the same search on **real Bitcoin data** and judge the winner with the **deflated Sharpe ratio (DSR)**, which asks whether the result beats what luck alone would produce for that many trials.

> **Disclaimer:** research and education only. Nothing here is financial advice or a trading system. The aim is to show how easily backtests mislead, not to find profitable strategies.

**Status:** v0.1 core (Stages 0-9 complete) plus a Streamlit GUI (`app.py`). Stage 7 E2 was run with 10 independent Aider sessions using local `qwen2.5-coder:7b`; each run made 1 scored call under a 160 s time limit (see [Running E2](#running-e2-the-ai-agent-test) and [roadmap](#roadmap)).

---

## The headline question

For *N* independent strategy trials on data with no signal, the best annualised Sharpe ratio you should *expect from luck alone* grows roughly like `sigma * sqrt(2 ln N)`. With one year of hourly bars and 1,000 independent trials, that is around **3** (see [`docs/math/`](docs/math/) and the [report PDF](docs/math/main.pdf)). A backtest showing "Sharpe 2.5" is therefore meaningless unless you also report *N*.

## What you will build

- A data pipeline for public Binance BTCUSDT hourly candles
- Three **null-world generators**: Gaussian noise, shuffled real returns, stationary block bootstrap
- A small **vectorised backtester** (no look-ahead, with costs) and a **strategy family library**
- A **trial logger** that records every backtest, the key to honest accounting
- **Statistics:** Sharpe, probabilistic Sharpe ratio (PSR), expected maximum Sharpe, **DSR**, Monte Carlo data-snooping p-values, effective number of trials
- An **agent harness**: a single locked-down `backtest` tool an AI coding agent can call, with every call counted
- A **LaTeX report** that pulls tables and figures directly from the code's results

## Quickstart

> Commands describe the intended interface; they come online as the roadmap stages complete.

```bash
git clone https://github.com/devmytho/fake-bitcoin-trap.git
cd fake-bitcoin-trap
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q

# 1. data
fbtrap download --symbol BTCUSDT --interval 1h --start 2019-01 --end 2026-11
# 2. fake worlds
fbtrap make-fakes --kind shuffle --n 100 --seed 0
# 3. grid search on one fake world, logged
fbtrap search --data fake:shuffle:0 --family sma_cross --budget 5000 --seed 0
# 4. judge the winner
fbtrap dsr --run-id <RUN_ID>
# 5. rebuild the report with fresh results
python scripts/export_latex.py && (cd docs/math && latexmk -pdf main.tex)
```

## Web GUI (Streamlit)

A local Streamlit app wraps the CLI and shows the results. It has six pages:

- **Overview:** the results tables and PDF figures from `results/`
- **Trial log and DSR:** browse runs and trials in `data/trials.db`, and compute the DSR
- **Data and fake worlds:** download BTC data and generate fake worlds
- **Grid search:** run a logged grid search on real or fake data
- **Backtest tool:** the agent harness tool, with one JSON spec at a time
- **Build report:** export tables and build `docs/math/main.pdf`

```bash
source .venv/bin/activate
pip install -e ".[gui]"     # installs streamlit
streamlit run app.py
```

Then open the local URL that Streamlit prints (usually http://localhost:8501).

## Running E2 (the AI agent test)

E2 is Stage 7. The committed runs used `experiments/run_e2_aider.py`: ten independent Aider sessions with local Ollama model `qwen2.5-coder:7b`, a clean sandbox per run, the fixed prompt `experiments/prompts/agent_task.md`, and a 160-second wall limit per run. Every run made one scored call. To repeat or extend E2:

1. Make sure fake worlds exist:
   ```bash
   fbtrap make-fakes --kind shuffle --n 10 --seed 0
   ```
2. For each run index `i` from `0` to `9`, start a **fresh** AI agent session. Give it only the text of `experiments/prompts/agent_task.md` and the harness command for that run:
   ```bash
   fbtrap backtest --data fake:shuffle:<i> --spec <file.json> --run-id e2_shuffle_0_<i> --budget 500
   ```
   The agent must not see other runs, `data/bars.parquet`, `results/`, or holdout data. Each run uses its own run id. Every scored call is logged in `data/trials.db`.
3. After each session, save one small JSON file at `results/agent_runs/e2_shuffle_0_<i>.json` that records the run:
   ```json
   {"run_id": "e2_shuffle_0_<i>", "generator": "shuffle"}
   ```
   Keep the agent's transcript and final claimed spec with it (for example in a `transcript` field or a `.txt` file next to it).
4. Summarise all runs and rebuild the report:
   ```bash
   python experiments/exp2_agent_noise.py --backend recorded
   fbtrap report
   ```
   This writes `results/table_e2_runs.csv` and `results/f4_agent_runs.pdf`. Then tick Stage 7 in the roadmap and update the status line.

If you have an agent command you can start from the shell, `experiments/exp2_agent_noise.py --backend command --command "<agent cmd>" --n-runs 10` runs it once per fake series. The command gets the env vars `FBT_BACKTEST_CMD`, `FBT_RUN_ID`, `FBT_BUDGET`, and `FBT_FAKE`. The agent must still write its own `results/agent_runs/<run_id>.json`.

## How it works (60 seconds)

```
real BTC returns ──► null generators ──► fake price paths (no skill possible)
                                              │
strategy family + parameter grid ─────────────┤
                                              ▼
                      backtest (signals shifted 1 bar, costs on turnover)
                                              │   every call logged ──► trials.db (N)
                                              ▼
                       best Sharpe among N trials  ──► looks great on noise
                                              │
real data ──► same search ──► best Sharpe ──► DSR(N, T, skew, kurtosis) ──► survives luck?
                                              │
                                   untouched holdout year as a final check
```

## Report and documentation

- [Report PDF](docs/math/main.pdf): the full maths, null models, DSR, experiments, and results.
- [Maths guide](docs/math/README.md): how to read and rebuild the report.
- [LaTeX source](docs/math/main.tex): the report source with tables and figures generated from `results/`.
- [Architecture](ARCHITECTURE.md), [design](DESIGN.md), and [agent rules](AGENT.md): how the project is built and how to work on it.

## Repository layout

```
fake-bitcoin-trap/
├── README.md  AGENT.md  DESIGN.md  ARCHITECTURE.md
├── docs/math/            # LaTeX report: maths + results pulled from the code
│   ├── main.pdf  main.tex  notation.tex  sections/  generated/
├── app.py                # Streamlit GUI for the CLI and results
├── src/fbtrap/           # library: data, generators, strategies, backtest, trials, stats, search
├── scripts/export_latex.py   # results/*.csv -> docs/math/generated/*.tex
├── experiments/          # exp1_noise_grid.py, exp2_agent_noise.py, exp3_real_dsr.py
├── results/              # CSV tables + figures (small, committed)
├── tests/
├── data/                 # git-ignored: raw zips, parquet, fakes, trials.db
└── notebooks/
```

## Experiments

| # | Question | Output |
|---|---|---|
| E1 | How good does the best of *N* grid-searched strategies look on pure noise? | best-Sharpe-vs-N curve; table by generator |
| E2 | How many ideas does an AI agent really try, and what does its winner look like on noise? | trial counts per run; best-Sharpe distribution |
| E3 | Does the best real-data strategy survive DSR and a Monte Carlo data-snooping test? | DSR, p-value, holdout result |
| E4 | How sensitive is everything to costs, null generator, and effective *N*? | ablation tables |

## Roadmap

- [x] **Stage 0:** repo, environment, CI
- [x] **Stage 1:** download and clean BTCUSDT 1h data; summary statistics
- [x] **Stage 2:** null generators (Gaussian, shuffle, stationary bootstrap) with tests
- [x] **Stage 3:** vectorised backtester with no-look-ahead property test, plus costs
- [x] **Stage 4:** trial logger (SQLite) that counts every backtest
- [x] **Stage 5:** statistics module (Sharpe, PSR, expected max, DSR, N_eff, MC p-value)
- [x] **Stage 6:** strategy families and the E1 grid experiment on noise
- [x] **Stage 7:** agent harness and E2 (10 Aider runs on local `qwen2.5-coder:7b`, 1 scored call each under a 160 s limit)
- [x] **Stage 8:** real data, holdout, E3 and E4
- [x] **Stage 9:** finish the LaTeX report and polish this README

## Results

*Filled in after E1-E3. The report pulls the same numbers automatically.*

| Setting | N trials | Best ann. Sharpe | Expected max from luck | DSR |
|---|---|---|---|---|
| Fake (shuffle), grid (50 series) | 4,116 | 0.69 (mean) | 1.38 | – |
| Fake, AI agent (10 Aider runs) | 1 per run | -1.11 to 0.19 (range) | – | – |
| Real BTC, grid (train) | 4,116 | 1.16 | 2.13 | 0.0056 |

The real-data winner does not survive DSR at raw N (4,116); the Monte Carlo
p-value is 0.020 (B=100). Its single holdout Sharpe is 0.20 (95% CI
[-1.77, 2.15]). Under the heuristic N_eff = 2.6 the DSR is 0.959; both are
reported as sensitivity results, not as evidence of skill.

## References

- D. H. Bailey and M. López de Prado, "The deflated Sharpe ratio," *J. Portfolio Management*, 2014.
- D. H. Bailey, J. Borwein, M. López de Prado, Q. J. Zhu, "Pseudo-mathematics and financial charlatanism," *Notices of the AMS*, 2014.
- A. W. Lo, "The statistics of Sharpe ratios," *Financial Analysts Journal*, 2002.
- H. White, "A reality check for data snooping," *Econometrica*, 2000.
- D. N. Politis and J. P. Romano, "The stationary bootstrap," *JASA*, 1994.

## Author

Debasish Mishra ([@devmytho](https://github.com/devmytho))

## License

TBD (MIT suggested).
