#!/usr/bin/env python3
"""E2: run or summarise subject-agent harness runs on null worlds.

Two backends are supported:

- ``command``: run an external AI agent command once per run. The command gets
  env vars FBT_BACKTEST_CMD, FBT_RUN_ID and FBT_BUDGET, and a clean working
  directory containing only the prompt and harness entry point.
- ``recorded``: summarise transcripts already placed in ``results/agent_runs``
  (one JSON file per run).

This script never invents agent runs. If no runs are available, no E2 table is
written and the report keeps its placeholder.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from fbtrap import config, data, generators, plots, stats
from fbtrap.trials import TrialLogger

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
AGENT_DIR = RESULTS / "agent_runs"
DB = ROOT / "data" / "trials.db"
PROMPT = ROOT / "experiments" / "prompts" / "agent_task.md"


def _summarise_recorded() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(AGENT_DIR.glob("*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        run_id = rec.get("run_id", path.stem)
        with TrialLogger(DB, run_id=run_id) as logger:
            df = logger.trials_frame()
            stored = logger.stored_returns_matrix()
        n_logged = len(df)
        if n_logged == 0:
            continue
        best_idx = int(np.nanargmax(df["sr_per_bar"].to_numpy(dtype=float)))
        best = df.iloc[best_idx]
        var_sr = float(np.nanvar(df["sr_per_bar"].to_numpy(dtype=float), ddof=1))
        n_eff = stats.effective_trials(stored) if stored.size else float(n_logged)
        sr0 = stats.expected_max_sharpe(n_logged, var_sr)
        sr0_eff = stats.expected_max_sharpe(max(1, int(round(n_eff))), var_sr)
        rows.append(
            {
                "run": run_id,
                "generator": rec.get("generator", ""),
                "n_logged": n_logged,
                "best_sr_ann": round(float(best["sr_annual"]), 3),
                "dsr_n_logged": round(
                    stats.psr(
                        float(best["sr_per_bar"]),
                        sr0,
                        int(best["n_bars"]),
                        float(best["skew"]),
                        float(best["kurt"]),
                    ),
                    4,
                ),
                "dsr_n_eff": round(
                    stats.psr(
                        float(best["sr_per_bar"]),
                        sr0_eff,
                        int(best["n_bars"]),
                        float(best["skew"]),
                        float(best["kurt"]),
                    ),
                    4,
                ),
            }
        )
    return rows


def _run_command(command: str, n_runs: int, budget: int, seed: int, kind: str) -> None:
    """Run an external subject-agent command once per independent fake series."""
    bars = data.load_bars(ROOT / "data" / "bars.parquet")
    train, _ = data.train_holdout_split(bars, config.HOLDOUT_DAYS)
    real = data.log_returns(train["close"])
    fakes = generators.generate_null(kind, real, n_runs, seed)
    AGENT_DIR.mkdir(parents=True, exist_ok=True)
    work = ROOT / "data" / "agent_sandbox"
    work.mkdir(parents=True, exist_ok=True)
    for i in range(n_runs):
        fake_path = work / f"fake_{i}.npy"
        np.save(fake_path, fakes[i].astype(np.float32))
        std_dir = ROOT / "data" / "fakes" / kind
        std_dir.mkdir(parents=True, exist_ok=True)
        np.save(std_dir / f"{i}.npy", fakes[i].astype(np.float32))
        run_id = f"e2_{kind}_{seed}_{i}"
        env = dict(os.environ)
        env["FBT_RUN_ID"] = run_id
        env["FBT_BUDGET"] = str(budget)
        env["FBT_FAKE"] = f"fake:{kind}:{i}"
        env["FBT_BACKTEST_CMD"] = (
            f"fbtrap backtest --data fake:{kind}:{i} --run-id {run_id} --budget {budget} --spec"
        )
        prompt = PROMPT.read_text(encoding="utf-8")
        subprocess.run(command, shell=True, env=env, check=False)
        # The external agent writes its transcript/final answer to AGENT_DIR.
        (AGENT_DIR / f"{run_id}.prompt.txt").write_text(prompt, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["recorded", "command"], default="recorded")
    parser.add_argument("--command", default="")
    parser.add_argument("--n-runs", type=int, default=10)
    parser.add_argument("--budget", type=int, default=config.HARNESS_BUDGET)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--kind", default="shuffle")
    args = parser.parse_args(argv)

    if args.backend == "command":
        if not args.command:
            parser.error("--command is required for the command backend")
        _run_command(args.command, args.n_runs, args.budget, args.seed, args.kind)

    rows = _summarise_recorded()
    if not rows:
        print("no recorded agent runs found; E2 table not written")
        return 0
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "table_e2_runs.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS / "table_e2_runs.caption.txt").write_text(
        "E2: subject-agent runs on null series. N is the number of scored harness calls."
    )
    grid_path = RESULTS / "e1_curves.csv"
    if grid_path.exists():
        ns: list[int] = []
        means: list[float] = []
        with grid_path.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["generator"] == "shuffle":
                    ns.append(int(row["n_trials"]))
                    means.append(float(row["mean_best_sr_ann"]))
        plots.plot_agent_runs(
            np.array([r["n_logged"] for r in rows]),
            np.array([r["best_sr_ann"] for r in rows]),
            np.array(ns),
            np.array(means),
            RESULTS / "f4_agent_runs.pdf",
        )
    print(f"wrote results/table_e2_runs.csv with {len(rows)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
