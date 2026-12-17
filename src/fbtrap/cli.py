"""fbtrap command line interface."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from . import config, data, generators, stats
from .harness import AgentHarness, BudgetExhausted
from .search import grid_search
from .trials import Metrics, TrialLogger, evaluate

DEFAULT_DB = Path("data/trials.db")
DEFAULT_BARS = Path("data/bars.parquet")


def _print_error(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)


def _returns_for_data(spec_str: str, max_index: int | None = None) -> tuple[str, np.ndarray]:
    """Resolve 'real' or 'fake:<kind>:<i>' to an in-sample returns array."""
    if spec_str == "real":
        bars = data.load_bars(DEFAULT_BARS)
        train, _ = data.train_holdout_split(bars, config.HOLDOUT_DAYS)
        return "real:train", data.log_returns(train["close"])
    if spec_str.startswith("fake:"):
        parts = spec_str.split(":")
        if len(parts) != 3:
            raise ValueError("fake dataset must look like fake:<kind>:<i>")
        kind, idx = parts[1], int(parts[2])
        path = Path("data/fakes") / kind / f"{idx}.npy"
        if not path.exists():
            raise OSError(f"fake series not found: {path}; run make-fakes first")
        return spec_str, np.load(path).astype(float)
    raise ValueError(f"unknown data {spec_str!r}")


def cmd_download(args: argparse.Namespace) -> int:
    bars, report = data.download_bars(
        symbol=args.symbol,
        interval=args.interval,
        start=args.start,
        end=args.end,
        raw_dir=Path("data/raw"),
        out_path=DEFAULT_BARS,
    )
    (Path("data") / "download_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    s = data.summary_stats(data.log_returns(bars["close"]))
    print(
        f"{args.symbol} {args.interval}: {len(bars)} bars "
        f"{report['start']} -> {report['end']}; "
        f"missing={report['missing_bars']}; mean={s['mean']:.3e} "
        f"std={s['std']:.3e} skew={s['skew']:.2f} kurt={s['kurtosis']:.2f}"
    )
    return 0


def cmd_make_fakes(args: argparse.Namespace) -> int:
    bars = data.load_bars(DEFAULT_BARS)
    train, _ = data.train_holdout_split(bars, config.HOLDOUT_DAYS)
    real = data.log_returns(train["close"])
    out_dir = Path("data/fakes") / args.kind
    out_dir.mkdir(parents=True, exist_ok=True)
    # One seeded batch, saved series by series.
    series = generators.generate_null(args.kind, real, args.n, args.seed, block=args.block)
    for i in range(args.n):
        np.save(out_dir / f"{i}.npy", series[i].astype(np.float32))
    print(f"wrote {args.n} {args.kind} fake series to {out_dir}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    dataset, returns = _returns_for_data(args.data)
    families = None if args.family == "all" else [args.family]
    run_id = args.run_id
    with TrialLogger(
        args.db,
        run_id=run_id,
        dataset=dataset,
        source="grid",
        seed=args.seed,
        cost=args.cost,
        planned_total=args.budget if args.budget is not None else None,
    ) as logger:
        out = grid_search(
            logger,
            returns,
            budget=args.budget,
            seed=args.seed,
            cost=args.cost,
            source="grid",
            families=families,
        )
    best = out["best"]
    assert isinstance(best, Metrics)
    print(
        f"run {logger.run_id}: N={out['n_trials']} T={best.n_bars} best_SR_ann={best.sr_annual:.3f}"
    )
    if out["best_spec"] is not None:
        print("best_spec:", json.dumps(out["best_spec"], sort_keys=True))
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    spec_path = Path(args.spec)
    if not spec_path.exists():
        raise OSError(f"spec file not found: {spec_path}")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if args.data is None:
        dataset, returns = _returns_for_data("real")
    else:
        dataset, returns = _returns_for_data(args.data)
    harness = AgentHarness(
        returns,
        args.db,
        run_id=args.run_id,
        dataset=dataset,
        budget=args.budget,
        cost=args.cost,
        seed=args.seed,
    )
    try:
        result = harness.backtest(spec)
    finally:
        harness.close()
    print(json.dumps(result, indent=2))
    return 0


def cmd_dsr(args: argparse.Namespace) -> int:
    import pandas as pd

    if not Path(args.db).exists():
        raise OSError(f"database not found: {args.db}")
    conn = __import__("sqlite3").connect(args.db)
    run = pd.read_sql_query("SELECT * FROM runs WHERE run_id = ?", conn, params=(args.run_id,))
    trials = pd.read_sql_query(
        "SELECT * FROM trials WHERE run_id = ? ORDER BY id",
        conn,
        params=(args.run_id,),
    )
    if run.empty or trials.empty:
        conn.close()
        raise ValueError(f"no trials found for run {args.run_id}")
    n = len(trials)
    valid = trials[np.isfinite(trials["sr_per_bar"].to_numpy(dtype=float))]
    best_row = valid.iloc[int(valid["sr_per_bar"].to_numpy().argmax())]
    sr_bar = float(best_row["sr_per_bar"])
    var_sr = float(np.var(valid["sr_per_bar"].to_numpy(dtype=float), ddof=1)) if n > 1 else 0.0
    n_eff: float = float(n)
    paths = trials["returns_path"].dropna().tolist()
    if len(paths) > 1:
        mat = np.vstack([np.load(p).astype(float) for p in paths])
        n_eff = stats.effective_trials(mat)
    t_bars = int(best_row["n_bars"])
    sr0 = stats.expected_max_sharpe(n, var_sr)
    sr0_eff = stats.expected_max_sharpe(max(1, int(round(n_eff))), var_sr)
    d_n = stats.psr(sr_bar, sr0, t_bars, float(best_row["skew"]), float(best_row["kurt"]))
    d_eff = stats.psr(sr_bar, sr0_eff, t_bars, float(best_row["skew"]), float(best_row["kurt"]))
    ann = math.sqrt(config.A_BARS_PER_YEAR)
    print(f"run_id={args.run_id} N={n} N_eff={n_eff:.1f} T={t_bars}")
    print(
        f"SR_ann={float(best_row['sr_annual']):.3f} "
        f"E[max]_ann={sr0 * ann:.3f} DSR(N)={d_n:.4f} "
        f"E[max]_eff_ann={sr0_eff * ann:.3f} DSR(N_eff)={d_eff:.4f}"
    )
    if args.holdout:
        bars = data.load_bars(DEFAULT_BARS)
        train, holdout = data.train_holdout_split(bars, config.HOLDOUT_DAYS)
        h_returns = data.log_returns(holdout["close"])
        spec = {
            "family": str(best_row["family"]),
            **json.loads(best_row["params_json"]),
        }
        with TrialLogger(
            args.db,
            run_id=f"{args.run_id}_holdout",
            dataset="real:holdout",
            source="manual",
            seed=0,
            cost=float(run.iloc[0]["cost"]),
            notes=f"single holdout evaluation of {args.run_id} winner",
        ) as hlog:
            hm = evaluate(spec, h_returns, hlog, cost=float(run.iloc[0]["cost"]), source="manual")
        print(
            f"holdout: SR_ann={hm.sr_annual:.3f} T={hm.n_bars} "
            f"se_ann~{math.sqrt(config.A_BARS_PER_YEAR / hm.n_bars):.3f}"
        )
    conn.close()
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    import subprocess

    root = Path(__file__).resolve().parents[2]
    rc = subprocess.call([sys.executable, str(root / "scripts" / "export_latex.py")])
    if rc != 0:
        return rc
    latexmk = "latexmk"
    rc = subprocess.call(
        [latexmk, "-pdf", "-interaction=nonstopmode", "main.tex"],
        cwd=root / "docs" / "math",
    )
    return rc if rc == 0 else 3


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fbtrap", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("download", help="download Binance klines")
    d.add_argument("--symbol", default="BTCUSDT")
    d.add_argument("--interval", default="1h")
    d.add_argument("--start", default="2019-01")
    d.add_argument("--end", default="2026-11")
    d.set_defaults(func=cmd_download)

    m = sub.add_parser("make-fakes", help="generate null worlds")
    m.add_argument("--kind", required=True, choices=["gaussian", "shuffle", "sbootstrap"])
    m.add_argument("--n", type=int, default=100)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--block", type=int, default=config.DEFAULT_BLOCK)
    m.set_defaults(func=cmd_make_fakes)

    s = sub.add_parser("search", help="grid search")
    s.add_argument("--data", required=True)
    s.add_argument("--family", default="all")
    s.add_argument("--budget", type=int, default=None)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--cost", type=float, default=config.DEFAULT_COST)
    s.add_argument("--run-id", default=None)
    s.add_argument("--db", default=str(DEFAULT_DB))
    s.set_defaults(func=cmd_search)

    b = sub.add_parser("backtest", help="agent harness tool (in-sample only)")
    b.add_argument("--spec", required=True)
    b.add_argument("--data", default=None)
    b.add_argument("--budget", type=int, default=config.HARNESS_BUDGET)
    b.add_argument("--cost", type=float, default=config.DEFAULT_COST)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--run-id", default=None)
    b.add_argument("--db", default=str(DEFAULT_DB))
    b.set_defaults(func=cmd_backtest)

    q = sub.add_parser("dsr", help="print DSR and luck benchmark for a run")
    q.add_argument("--run-id", required=True)
    q.add_argument("--holdout", action="store_true")
    q.add_argument("--db", default=str(DEFAULT_DB))
    q.set_defaults(func=cmd_dsr)

    r = sub.add_parser("report", help="export tables and build the PDF")
    r.set_defaults(func=cmd_report)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except BudgetExhausted as exc:
        _print_error(str(exc))
        return 4
    except ValueError as exc:
        _print_error(str(exc))
        return 2
    except OSError as exc:
        _print_error(str(exc))
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
