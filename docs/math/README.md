# Maths and results report

LaTeX source for *The Fake Bitcoin Trap: Mathematical Foundations and Results*.

The report has two jobs:

1. **Maths:** derive every statistic the code uses (Sections 1-7), each mapped to a module.
2. **Research from the code base:** Section 8 is assembled automatically from the experiments' output in `results/`, so the report always reflects the latest run.

## Structure

| File | Content | Code module |
|---|---|---|
| `main.tex` | Root, theorem environments, bibliography, `\resfig` / `\resinput` helpers | n/a |
| `notation.tex` | Shared macros | n/a |
| `sections/01_null_models.tex` | Returns, no-skill proposition, Gaussian / shuffle / stationary-bootstrap nulls | `data.py`, `generators.py` |
| `sections/02_backtest.tex` | Position timing, no-look-ahead proof, costs, strategy families | `backtest.py`, `strategies.py` |
| `sections/03_sharpe_statistics.tex` | Sharpe ratio, annualisation, asymptotic variance (delta-method proof) | `stats.py` |
| `sections/04_multiple_testing.tex` | Expected maximum of N trials (Gumbel derivation), effective N | `stats.py`, E1 |
| `sections/05_deflated_sharpe.tex` | PSR, DSR, worked example, limits | `stats.py`, E3 |
| `sections/06_monte_carlo.tex` | Monte Carlo data-snooping p-value, validity proof, holdout | `stats.py`, E1/E3 |
| `sections/07_agent_accounting.tex` | Counting trials for an AI agent; lower-bound argument | `harness.py`, E2 |
| `sections/08_results.tex` | Auto-assembled experimental results | `experiments/` |
| `generated/` | Output of `scripts/export_latex.py` (git-tracked or ignored, your choice) | n/a |

## How results flow into the report

```
experiments/*.py  ──►  results/table_<name>.csv   (+ optional table_<name>.caption.txt)
                  ──►  results/<figure>.pdf|png
                              │
        python scripts/export_latex.py
                              ▼
            docs/math/generated/table_<name>.tex
                              │
                    latexmk -pdf main.tex
```

Expected names used by Section 8 (create them from the experiments):

| Tables (`results/`) | Figures (`results/`) |
|---|---|
| `table_e1_summary.csv` | `f2_best_sharpe_vs_n.pdf` |
| `table_e2_runs.csv` | `f3_best_sharpe_by_generator.pdf` |
| `table_e3_real.csv` | `f4_agent_runs.pdf` |
| `table_e4_sensitivity.csv` | `f5_real_vs_luck.pdf`, `f6_sensitivity.pdf` |

Anything missing shows as a placeholder, so the report builds at every stage.

Suggested columns:

- `table_e1_summary.csv`: `generator, n_series, n_trials, mean_best_sr_ann, p05, p95, theory_expected_max`
- `table_e2_runs.csv`: `run, generator, n_logged, best_sr_ann, dsr_n_logged, dsr_n_eff`
- `table_e3_real.csv`: `setting, n_trials, n_eff, t_bars, sr_ann, expected_max_luck, dsr, mc_p_value, holdout_sr_ann`
- `table_e4_sensitivity.csv`: `cost_bps, generator, best_sr_ann, dsr`

## Build

```bash
python scripts/export_latex.py            # from the repo root
cd docs/math && latexmk -pdf main.tex     # build the PDF
latexmk -c                                # clean auxiliary files
```

## Conventions

- Per-bar quantities carry no subscript; annualised Sharpe is `\SRann`.
- Kurtosis is **raw** (normal = 3) everywhere, matching the DSR formula.
- `N` = trials, `T` = bars, `A` = 8760 bars per year.
- Equation labels use `eq:`, theorems `thm:`, propositions `prop:`, sections `sec:`.

## Workflow suggestion

For each stage: read the section, attempt the derivation yourself, implement, test, then update the report. If code and maths disagree, resolve it explicitly instead of silently changing either one. Fill the Conclusions subsection in Section 8 only after E3 and E4, in neutral wording.
