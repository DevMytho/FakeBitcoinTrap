#!/usr/bin/env python3
"""E3: real-data grid search, DSR, MC p-value, single holdout evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import tempfile
from pathlib import Path

import numpy as np

from fbtrap import config, data, generators, plots, stats, strategies
from fbtrap.search import grid_search
from fbtrap.trials import TrialLogger, evaluate

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DB = ROOT / "data" / "trials.db"
SPECS = strategies.enumerate_specs()
N_TRIALS = len(SPECS)

_REAL_RETURNS: np.ndarray | None = None


def _mc_worker(task: tuple[str, int, int, float]) -> float:
    gen, idx, seed, cost = task
    assert _REAL_RETURNS is not None
    r = generators.generate_null(gen, _REAL_RETURNS, 1, seed)[0]
    with tempfile.TemporaryDirectory() as tmp:
        with TrialLogger(
            Path(tmp) / "trials.db",
            run_id=f"e3_mc_{gen}_{idx}",
            dataset=f"fake:{gen}:{idx}",
            source="grid",
            seed=seed,
            cost=cost,
        ) as logger:
            out = grid_search(logger, r, cost=cost, seed=seed, source="grid")
    metrics = out["metrics"]
    sr = np.array([m.sr_annual for m in metrics], dtype=float)
    return float(np.nanmax(sr))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mc-b", type=int, default=100)
    parser.add_argument("--mc-kind", default="shuffle")
    parser.add_argument("--cost", type=float, default=config.DEFAULT_COST)
    parser.add_argument("--workers", type=int, default=min(12, mp.cpu_count()))
    parser.add_argument("--skip-holdout", action="store_true")
    args = parser.parse_args(argv)

    global _REAL_RETURNS
    bars = data.load_bars(ROOT / "data" / "bars.parquet")
    train, holdout = data.train_holdout_split(bars, config.HOLDOUT_DAYS)
    real_returns = data.log_returns(train["close"])
    holdout_returns = data.log_returns(holdout["close"])
    _REAL_RETURNS = real_returns
    t_bars = len(real_returns)

    # 1. Search on the real training data; every trial is logged.
    run_id = "e3_real_grid"
    with TrialLogger(
        DB,
        run_id=run_id,
        dataset="real:train",
        source="grid",
        seed=0,
        cost=args.cost,
        max_stored_returns=300,
        returns_dir=ROOT / "data" / "trial_returns",
        planned_total=N_TRIALS,
    ) as logger:
        out = grid_search(logger, real_returns, cost=args.cost, seed=0, source="grid")
        n = logger.trial_count
        best = out["best"]
        best_spec = out["best_spec"]
        assert best is not None and best_spec is not None
        df = logger.trials_frame()
        stored = logger.stored_returns_matrix()

    sr_bars = df["sr_per_bar"].to_numpy(dtype=float)
    valid = sr_bars[np.isfinite(sr_bars)]
    var_sr = float(np.var(valid, ddof=1)) if len(valid) > 1 else 0.0
    n_eff = float(stats.effective_trials(stored)) if stored.size else float(n)
    sr_hat = float(best.sr_per_bar)
    sr0_n = stats.expected_max_sharpe(n, var_sr)
    n_eff_int = max(1, int(round(n_eff)))
    sr0_eff = stats.expected_max_sharpe(n_eff_int, var_sr)
    dsr_n = stats.psr(sr_hat, sr0_n, t_bars, best.skew, best.kurt)
    dsr_eff = stats.psr(sr_hat, sr0_eff, t_bars, best.skew, best.kurt)
    ann = math.sqrt(config.A_BARS_PER_YEAR)

    # 2. Monte Carlo data-snooping test: identical grid on fake series.
    null_bests: list[float] = []
    if args.mc_b > 0:
        tasks = [(args.mc_kind, i, 700000 + i, args.cost) for i in range(args.mc_b)]
        if args.workers <= 1:
            null_bests = [_mc_worker(t) for t in tasks]
        else:
            ctx = mp.get_context("fork")
            with ctx.Pool(processes=args.workers) as pool:
                null_bests = list(pool.map(_mc_worker, tasks))
        mc_p = stats.mc_pvalue(best.sr_annual, np.array(null_bests))
    else:
        mc_p = float("nan")

    # 3. Holdout: evaluate the single winner once, at the end, and log it.
    holdout_sr = float("nan")
    holdout_ci: tuple[float, float] = (float("nan"), float("nan"))
    holdout_n = 0
    if not args.skip_holdout:
        with TrialLogger(
            DB,
            run_id="e3_holdout",
            dataset="real:holdout",
            source="manual",
            seed=0,
            cost=args.cost,
            notes=f"single holdout evaluation of winner from {run_id}",
        ) as hlog:
            hm = evaluate(best_spec, holdout_returns, hlog, cost=args.cost, source="manual")
            holdout_n = hlog.trial_count
        holdout_sr = hm.sr_annual
        se = math.sqrt(config.A_BARS_PER_YEAR / hm.n_bars)
        holdout_ci = (hm.sr_annual - 1.96 * se, hm.sr_annual + 1.96 * se)

    # Tables.
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "setting": f"real train (N, {args.mc_kind} MC)",
            "n_trials": n,
            "n_eff": round(n_eff, 1),
            "t_bars": t_bars,
            "sr_ann": round(best.sr_annual, 3),
            "expected_max_luck": round(sr0_n * ann, 3),
            "dsr": round(dsr_n, 4),
            "mc_p_value": round(mc_p, 4) if np.isfinite(mc_p) else "",
            "holdout_sr_ann": round(holdout_sr, 3) if np.isfinite(holdout_sr) else "",
        },
        {
            "setting": "real train (N_eff)",
            "n_trials": n_eff_int,
            "n_eff": round(n_eff, 1),
            "t_bars": t_bars,
            "sr_ann": round(best.sr_annual, 3),
            "expected_max_luck": round(sr0_eff * ann, 3),
            "dsr": round(dsr_eff, 4),
            "mc_p_value": "-",
            "holdout_sr_ann": "-",
        },
    ]
    with (RESULTS / "table_e3_real.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS / "table_e3_real.caption.txt").write_text(
        "E3: real-data grid-searched winner judged against luck alone. "
        f"Monte Carlo p-value uses B={args.mc_b} null searches. "
        "Holdout is one single evaluation of the winner."
    )
    np.save(RESULTS / "e3_null_bests.npy", np.array(null_bests, dtype=float))
    plots.plot_real_vs_luck(
        best.sr_annual,
        sr0_n * ann,
        sr0_eff * ann if n_eff_int != n else None,
        RESULTS / "f5_real_vs_luck.pdf",
    )
    print(
        f"E3: N={n} N_eff={n_eff:.1f} T={t_bars} "
        f"SR_ann={best.sr_annual:.3f} E[max]_ann={sr0_n * ann:.3f} "
        f"DSR(N)={dsr_n:.4f} DSR(N_eff)={dsr_eff:.4f} "
        f"MC_p={mc_p:.4f} holdout_SR_ann={holdout_sr:.3f} "
        f"holdout_CI=({holdout_ci[0]:.2f},{holdout_ci[1]:.2f}) holdout_n={holdout_n}"
    )
    print("best_spec:", json.dumps(best_spec, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
