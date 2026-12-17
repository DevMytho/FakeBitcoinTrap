#!/usr/bin/env python3
"""E1: grid search on null worlds -> results/e1_*.csv, f1/f2/f3 figures."""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from fbtrap import config, data, generators, plots, stats, strategies
from fbtrap.search import grid_search
from fbtrap.trials import TrialLogger

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SPECS = strategies.enumerate_specs()
N_TRIALS = len(SPECS)
N_GRID = sorted({n for n in (10, 30, 100, 300, 1000, 3000, N_TRIALS) if n <= N_TRIALS})

# Shared read-only data for forked workers.
_REAL_RETURNS: np.ndarray | None = None


def _worker(task: tuple[str, int, int, float]) -> dict[str, Any]:
    gen, idx, seed, cost = task
    assert _REAL_RETURNS is not None
    r = generators.generate_null(gen, _REAL_RETURNS, 1, seed)[0]
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "trials.db"
        with TrialLogger(
            db,
            run_id=f"e1_{gen}_{idx}",
            dataset=f"fake:{gen}:{idx}",
            source="grid",
            seed=seed,
            cost=cost,
        ) as logger:
            out = grid_search(logger, r, cost=cost, seed=seed, source="grid")
            n_logged = logger.trial_count
    metrics = out["metrics"]
    sr = np.array([m.sr_annual for m in metrics], dtype=float)
    best = float(np.nanmax(sr)) if np.isfinite(sr).any() else float("nan")
    return {
        "generator": gen,
        "seed": seed,
        "n_trials": n_logged,
        "best_sr_ann": best,
        "sr_ann": sr.tolist(),
    }


def _run_series(
    gen: str, n_series: int, base_seed: int, cost: float, workers: int
) -> list[dict[str, Any]]:
    tasks = [(gen, i, base_seed + i, cost) for i in range(n_series)]
    if workers <= 1:
        return [_worker(t) for t in tasks]
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=workers) as pool:
        return list(pool.map(_worker, tasks))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-series", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cost", type=float, default=config.DEFAULT_COST)
    parser.add_argument("--workers", type=int, default=min(12, mp.cpu_count()))
    parser.add_argument(
        "--generators",
        default="gaussian,shuffle,sbootstrap",
        help="comma-separated null generators",
    )
    args = parser.parse_args(argv)

    global _REAL_RETURNS
    bars = data.load_bars(ROOT / "data" / "bars.parquet")
    train, _ = data.train_holdout_split(bars, config.HOLDOUT_DAYS)
    _REAL_RETURNS = data.log_returns(train["close"])
    t_bars = len(_REAL_RETURNS)
    gens = [g.strip() for g in args.generators.split(",") if g.strip()]

    RESULTS.mkdir(parents=True, exist_ok=True)
    # F1: real vs fake price path (same scale) from the first shuffle fake.
    fake0 = generators.generate_null("shuffle", _REAL_RETURNS, 1, args.seed)[0]
    real_eq = generators.returns_to_prices(_REAL_RETURNS)
    fake_eq = generators.returns_to_prices(fake0)
    plots.plot_price_paths(
        real_eq / real_eq[0], fake_eq / fake_eq[0], RESULTS / "f1_real_vs_fake.pdf"
    )

    curves: dict[str, dict[str, np.ndarray]] = {}
    best_by_gen: dict[str, np.ndarray] = {}
    summary_rows: list[dict[str, Any]] = []
    all_best_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []

    theory = np.array(
        [
            stats.expected_max_sharpe(int(n), 1.0 / t_bars) * np.sqrt(config.A_BARS_PER_YEAR)
            for n in N_GRID
        ]
    )

    for gi, gen in enumerate(gens):
        print(f"[E1] {gen}: {args.n_series} series x {N_TRIALS} trials", flush=True)
        runs = _run_series(gen, args.n_series, args.seed + 10000 * gi, args.cost, args.workers)
        mat = np.vstack([np.asarray(r["sr_ann"], dtype=float) for r in runs])  # (S, N)
        running = np.fmax.accumulate(mat, axis=1)
        ns = [n for n in N_GRID if n <= mat.shape[1]]
        mean = np.array([np.nanmean(running[:, n - 1]) for n in ns])
        p05 = np.array([np.nanpercentile(running[:, n - 1], 5) for n in ns])
        p95 = np.array([np.nanpercentile(running[:, n - 1], 95) for n in ns])
        curves[gen] = {"mean": mean, "p05": p05, "p95": p95}
        bests = np.nanmax(mat, axis=1)
        best_by_gen[gen] = bests

        for n, m, lo, hi, th in zip(ns, mean, p05, p95, theory[: len(ns)], strict=True):
            curve_rows.append(
                {
                    "generator": gen,
                    "n_trials": n,
                    "mean_best_sr_ann": float(m),
                    "p05": float(lo),
                    "p95": float(hi),
                    "theory_expected_max": float(th),
                }
            )
        summary_rows.append(
            {
                "generator": gen,
                "n_series": args.n_series,
                "n_trials": int(mat.shape[1]),
                "mean_best_sr_ann": float(np.nanmean(bests)),
                "p05": float(np.nanpercentile(bests, 5)),
                "p95": float(np.nanpercentile(bests, 95)),
                "theory_expected_max": float(theory[-1]),
            }
        )
        for r in runs:
            all_best_rows.append(
                {
                    "generator": gen,
                    "seed": r["seed"],
                    "n_trials": r["n_trials"],
                    "best_sr_ann": r["best_sr_ann"],
                }
            )

    # Write tables and figures.
    def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(RESULTS / "table_e1_summary.csv", summary_rows)
    write_csv(RESULTS / "e1_curves.csv", curve_rows)
    write_csv(RESULTS / "e1_best_by_generator.csv", all_best_rows)
    (RESULTS / "table_e1_summary.caption.txt").write_text(
        "E1: best annualised Sharpe on null series at full grid size, by generator. "
        "Theory assumes independent trials; empirical trials are correlated."
    )
    ns_arr = np.array([n for n in N_GRID if n <= N_TRIALS])
    plots.plot_best_sharpe_vs_n(
        curves, ns_arr, theory[: len(ns_arr)], RESULTS / "f2_best_sharpe_vs_n.pdf"
    )
    plots.plot_best_sharpe_by_generator(best_by_gen, RESULTS / "f3_best_sharpe_by_generator.pdf")
    print("wrote results/table_e1_summary.csv, e1_curves.csv, f1-f3 figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
