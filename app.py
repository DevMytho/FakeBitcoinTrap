"""Streamlit viewer and GUI for the fbtrap command line tool.

Run from the project root:

    streamlit run app.py
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import sqlite3
from argparse import Namespace
from pathlib import Path

import pandas as pd
import streamlit as st

from fbtrap import cli, config
from fbtrap.harness import BudgetExhausted

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

DB = Path("data/trials.db")
BARS = Path("data/bars.parquet")
RESULTS = Path("results")

st.set_page_config(page_title="Fake Bitcoin Trap", layout="wide")


def _pdf_view(path: Path, height: int = 520) -> None:
    if not path.exists():
        st.caption(f"missing: {path}")
        return
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    st.iframe(f"data:application/pdf;base64,{b64}", height=height)
    st.download_button(
        f"Download {path.name}", path.read_bytes(), file_name=path.name, key=path.name
    )


def _load_runs(db: Path) -> pd.DataFrame:
    if not db.exists():
        return pd.DataFrame()
    conn = sqlite3.connect(db)
    try:
        df = pd.read_sql_query(
            "SELECT r.run_id, r.created_at, r.dataset, r.source, r.seed, r.cost, "
            "(SELECT COUNT(*) FROM trials t WHERE t.run_id = r.run_id) AS n_trials "
            "FROM runs r ORDER BY r.created_at DESC",
            conn,
        )
    finally:
        conn.close()
    return df


def _load_trials(db: Path, run_id: str) -> pd.DataFrame:
    conn = sqlite3.connect(db)
    try:
        return pd.read_sql_query(
            "SELECT id, family, params_json, is_duplicate, n_bars, sr_annual, "
            "total_return, max_drawdown, turnover FROM trials "
            "WHERE run_id = ? ORDER BY id",
            conn,
            params=(run_id,),
        )
    finally:
        conn.close()


@st.cache_data(show_spinner=False)
def _csv(name: str, mtime: float) -> pd.DataFrame:
    _ = mtime
    return pd.read_csv(RESULTS / name)


def _show_csv(name: str) -> None:
    path = RESULTS / name
    if not path.exists():
        st.caption(f"missing: results/{name}")
        return
    st.markdown(f"**`results/{name}`**")
    st.dataframe(_csv(name, path.stat().st_mtime), width="stretch")


with st.sidebar:
    st.title("Fake Bitcoin Trap")
    page = st.radio(
        "Page",
        [
            "Overview",
            "Trial log and DSR",
            "Data and fake worlds",
            "Grid search",
            "Backtest tool",
            "Build report",
        ],
    )
    st.caption("Research and education only. Not financial advice.")


if page == "Overview":
    st.header("Overview")
    st.caption("Tables and figures from the last runs. Files come from `results/`.")
    st.subheader("Results tables")
    for name in (
        "table_e1_summary.csv",
        "table_e3_real.csv",
        "table_e4_sensitivity.csv",
        "table_e2_runs.csv",
    ):
        _show_csv(name)
    st.subheader("Figures")
    figs = sorted(RESULTS.glob("f*.pdf"))
    if not figs:
        st.info("No figures found. Run the experiments first.")
    else:
        pick = st.selectbox("Figure", [p.name for p in figs])
        _pdf_view(RESULTS / pick)

elif page == "Trial log and DSR":
    st.header("Trial log and DSR")
    db = st.text_input("Database", str(DB))
    runs = _load_runs(Path(db))
    if runs.empty:
        st.info("No runs found. Run a grid search first.")
    else:
        st.dataframe(runs, width="stretch")
        run_id = st.selectbox("Run", runs["run_id"].tolist())
        trials = _load_trials(Path(db), run_id)
        st.markdown(f"Trials in `{run_id}`: **{len(trials)}**")
        st.dataframe(trials, width="stretch")
        holdout = st.checkbox(
            "Also score the winner on the holdout (single use, logged)", value=False
        )
        if st.button("Compute DSR"):
            buf = io.StringIO()
            ns = Namespace(run_id=run_id, holdout=holdout, db=db)
            try:
                with contextlib.redirect_stdout(buf):
                    rc = cli.cmd_dsr(ns)
            except Exception as exc:  # noqa: BLE001
                st.error(f"{type(exc).__name__}: {exc}")
            else:
                if rc == 0:
                    st.code(buf.getvalue())
                else:
                    st.error(buf.getvalue() or f"exit code {rc}")

elif page == "Data and fake worlds":
    st.header("Data and fake worlds")
    st.subheader("Download real data")
    st.caption("Source: Binance public klines. This needs internet access and can take time.")
    with st.form("download_form"):
        c1, c2, c3, c4 = st.columns(4)
        symbol = c1.text_input("Symbol", "BTCUSDT")
        interval = c2.text_input("Interval", "1h")
        start = c3.text_input("Start", "2019-01")
        end = c4.text_input("End", "2026-11")
        go = st.form_submit_button("Download")
    if go:
        buf = io.StringIO()
        ns = Namespace(symbol=symbol, interval=interval, start=start, end=end)
        try:
            with contextlib.redirect_stdout(buf):
                rc = cli.cmd_download(ns)
        except Exception as exc:  # noqa: BLE001
            st.error(f"{type(exc).__name__}: {exc}")
        else:
            if rc == 0:
                st.success(buf.getvalue().strip())
            else:
                st.error(buf.getvalue() or f"exit code {rc}")

    st.subheader("Make fake worlds")
    st.caption("Generates null series from in-sample real returns and saves them to data/fakes.")
    with st.form("fakes_form"):
        c1, c2, c3, c4 = st.columns(4)
        kind = c1.selectbox("Generator", ["shuffle", "gaussian", "sbootstrap"])
        n = c2.number_input("Number of series", min_value=1, max_value=500, value=50)
        seed = c3.number_input("Seed", min_value=0, value=0)
        block = c4.number_input("Block length", min_value=1, value=config.DEFAULT_BLOCK)
        go = st.form_submit_button("Generate")
    if go:
        buf = io.StringIO()
        ns = Namespace(kind=kind, n=int(n), seed=int(seed), block=int(block))
        try:
            with contextlib.redirect_stdout(buf):
                rc = cli.cmd_make_fakes(ns)
        except Exception as exc:  # noqa: BLE001
            st.error(f"{type(exc).__name__}: {exc}")
        else:
            if rc == 0:
                st.success(buf.getvalue().strip())
            else:
                st.error(buf.getvalue() or f"exit code {rc}")

elif page == "Grid search":
    st.header("Grid search")
    st.caption("Every tested spec is logged in the trial database.")
    with st.form("search_form"):
        c1, c2, c3 = st.columns(3)
        data_src = c1.selectbox("Data", ["real", "fake"])
        fake_spec = ""
        if data_src == "fake":
            fake_spec = c1.text_input(
                "Fake series", "fake:shuffle:0", help="Format: fake:<kind>:<index>"
            )
        family = c2.selectbox("Family", ["all", *config.FAMILIES])
        budget = c3.number_input("Budget (max specs)", min_value=1, value=4116)
        c4, c5, c6 = st.columns(3)
        seed = c4.number_input("Seed", min_value=0, value=0)
        cost = c5.number_input(
            "Cost per turnover", min_value=0.0, value=config.DEFAULT_COST, format="%.4f"
        )
        run_id = c6.text_input("Run id (optional)", "")
        go = st.form_submit_button("Run search")
    if go:
        ns = Namespace(
            data="real" if data_src == "real" else fake_spec,
            family=family,
            budget=int(budget),
            seed=int(seed),
            cost=float(cost),
            run_id=run_id or None,
            db=str(DB),
        )
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc = cli.cmd_search(ns)
        except Exception as exc:  # noqa: BLE001
            st.error(f"{type(exc).__name__}: {exc}")
        else:
            if rc == 0:
                st.success(buf.getvalue().strip())
                st.cache_data.clear()
            else:
                st.error(buf.getvalue() or f"exit code {rc}")

elif page == "Backtest tool":
    st.header("Backtest tool")
    st.caption(
        "The agent harness tool. It returns scalar metrics only and counts every call. "
        "Default data is the in-sample real series."
    )
    default_spec = json.dumps(
        {"family": "sma_cross", "params": {"fast": 10, "slow": 50}, "direction": "long_short"},
        indent=2,
    )
    spec_text = st.text_area("Spec (JSON)", default_spec, height=140)
    with st.form("backtest_form"):
        c1, c2, c3 = st.columns(3)
        data_src = c1.selectbox("Data", ["real", "fake"])
        fake_spec = ""
        if data_src == "fake":
            fake_spec = c1.text_input("Fake series", "fake:shuffle:0")
        budget = c2.number_input("Budget", min_value=1, value=config.HARNESS_BUDGET)
        cost = c3.number_input("Cost", min_value=0.0, value=config.DEFAULT_COST, format="%.4f")
        c4, c5 = st.columns(2)
        seed = c4.number_input("Seed", min_value=0, value=0)
        run_id = c5.text_input("Run id (optional)", "")
        go = st.form_submit_button("Backtest")
    if go:
        try:
            spec = json.loads(spec_text)
            ns = Namespace(
                spec="",
                data=None if data_src == "real" else fake_spec,
                budget=int(budget),
                cost=float(cost),
                seed=int(seed),
                run_id=run_id or None,
                db=str(DB),
            )
            spec_file = ROOT / "data" / "_gui_spec.json"
            spec_file.parent.mkdir(parents=True, exist_ok=True)
            spec_file.write_text(json.dumps(spec), encoding="utf-8")
            ns.spec = str(spec_file)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.cmd_backtest(ns)
        except BudgetExhausted as exc:
            st.error(str(exc))
        except Exception as exc:  # noqa: BLE001
            st.error(f"{type(exc).__name__}: {exc}")
        else:
            if rc == 0:
                st.json(json.loads(buf.getvalue()))
            else:
                st.error(buf.getvalue() or f"exit code {rc}")

elif page == "Build report":
    st.header("Build report")
    st.caption("Exports results/*.csv to LaTeX tables and builds docs/math/main.pdf.")
    if st.button("Run report build"):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            rc = cli.cmd_report(Namespace())
        out = buf.getvalue()
        if rc == 0:
            st.success("Report built: docs/math/main.pdf")
        else:
            st.error(f"Report build failed with exit code {rc}")
        st.code(out[-4000:] if out else "(no output)")
    st.markdown("Existing report:")
    _pdf_view(Path("docs/math/main.pdf"), height=700)
