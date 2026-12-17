#!/usr/bin/env python3
"""E4: sensitivity of best Sharpe and DSR to costs and null generator."""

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
N_TRIALS = len(strategies.enumerate_specs())


def _search_one(task: tuple[str, float, int, float | None]) -> dict[str, Any]:
    label, cost, seed, fake_seed = task
    bars = data.load_bars(ROOT / "data" / "bars.parquet")
    train, _ = data.train_holdout_split(bars, config.HOLDOUT_DAYS)
    real = data.log_returns(train["close"])
    if fake_seed is not None:
        r = generators.generate_null(label, real, 1, fake_seed)[0]
    else:
        r = real
    with tempfile.TemporaryDirectory() as tmp:
        with TrialLogger(
            Path(tmp) / "trials.db",
            run_id=f"e4_{label}_{cost}",
            dataset=label if fake_seed is None else f"fake:{label}:0",
            source="grid",
            seed=seed,
            cost=cost,
        ) as logger:
            out = grid_search(logger, r, cost=cost, seed=seed, source="grid")
            df = logger.trials_frame()
    best = out["best"]
    assert best is not None
    sr_bars = df["sr_per_bar"].to_numpy(dtype=float)
    valid = sr_bars[np.isfinite(sr_bars)]
    var_sr = float(np.var(valid, ddof=1)) if len(valid) > 1 else 0.0
    sr0 = stats.expected_max_sharpe(N_TRIALS, var_sr)
    dsr = stats.psr(best.sr_per_bar, sr0, best.n_bars, best.skew, best.kurt)
    return {
        "label": label,
        "cost_bps": cost * 10000.0,
        "best_sr_ann": best.sr_annual,
        "dsr": dsr,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(8, mp.cpu_count()))
    args = parser.parse_args(argv)

    cost_bps = [0.0, 5.0, 10.0, 20.0]
    tasks: list[tuple[str, float, int, float | None]] = [
        ("real", bps / 10000.0, 0, None) for bps in cost_bps
    ]
    for i, gen in enumerate(("gaussian", "shuffle", "sbootstrap")):
        tasks.append((gen, config.DEFAULT_COST, 500 + i, 9000 + i))

    if args.workers <= 1:
        results = [_search_one(t) for t in tasks]
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=args.workers) as pool:
            results = list(pool.map(_search_one, tasks))

    real_rows = sorted([r for r in results if r["label"] == "real"], key=lambda r: r["cost_bps"])
    gen_rows = [r for r in results if r["label"] != "real"]
    rows = [
        {
            "cost_bps": int(round(r["cost_bps"])),
            "generator": r["label"],
            "best_sr_ann": round(r["best_sr_ann"], 3),
            "dsr": round(r["dsr"], 4),
        }
        for r in [*real_rows, *gen_rows]
    ]
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "table_e4_sensitivity.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS / "table_e4_sensitivity.caption.txt").write_text(
        "E4: sensitivity to round-trip cost (real training data) and to null generator "
        "(one null series per generator at 10 bps). DSR uses raw N."
    )
    plots.plot_sensitivity(
        [r["cost_bps"] for r in real_rows],
        [r["best_sr_ann"] for r in real_rows],
        [r["dsr"] for r in real_rows],
        RESULTS / "f6_sensitivity.pdf",
    )
    for r in rows:
        print(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
