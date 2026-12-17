"""Figures F1-F6 to results/."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_best_sharpe_vs_n(
    curves: dict[str, dict[str, np.ndarray]],
    ns: np.ndarray,
    theory: np.ndarray,
    path: Path,
) -> Path:
    """F2: mean and 5-95 band of best Sharpe vs N, with theory curve."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ns, theory, "k--", label="theory E[max]")
    for gen, data in curves.items():
        mean = data["mean"]
        lo = data["p05"]
        hi = data["p95"]
        ax.plot(ns, mean, label=f"{gen} mean")
        ax.fill_between(ns, lo, hi, alpha=0.15)
    ax.set_xscale("log")
    ax.set_xlabel("number of trials N")
    ax.set_ylabel("best annualised Sharpe")
    ax.set_title("Best Sharpe on pure noise vs N")
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_best_sharpe_by_generator(best_by_gen: dict[str, np.ndarray], path: Path) -> Path:
    """F3: distribution of full-grid best Sharpe by generator."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    data = [best_by_gen[g] for g in best_by_gen]
    labels = list(best_by_gen)
    ax.boxplot(data, tick_labels=labels, showfliers=False)
    for i, g in enumerate(labels, start=1):
        vals = best_by_gen[g]
        jitter = np.random.default_rng(0).normal(0, 0.03, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=12, alpha=0.6)
    ax.set_ylabel("best annualised Sharpe")
    ax.set_title("Best Sharpe at full grid size, by null generator")
    return _save(fig, path)


def plot_agent_runs(
    n_logged: np.ndarray,
    best_sr: np.ndarray,
    grid_ns: np.ndarray,
    grid_mean: np.ndarray,
    path: Path,
) -> Path:
    """F4: agent N per run and best Sharpe vs N with grid baseline."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.hist(n_logged, bins=min(10, max(1, len(n_logged))))
    ax1.set_xlabel("logged calls N")
    ax1.set_ylabel("runs")
    ax1.set_title("Calls per agent run")
    ax2.scatter(n_logged, best_sr, label="agent runs")
    if len(grid_ns):
        ax2.plot(grid_ns, grid_mean, "k--", label="grid baseline")
    ax2.set_xscale("log")
    ax2.set_xlabel("logged calls N")
    ax2.set_ylabel("best annualised Sharpe")
    ax2.set_title("Agent best Sharpe vs N")
    ax2.legend(fontsize=8)
    return _save(fig, path)


def plot_real_vs_luck(
    sr_ann: float,
    sr0_ann: float,
    sr0_neff_ann: float | None,
    path: Path,
) -> Path:
    """F5: real-data winner's Sharpe against luck thresholds."""
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["winner", "E[max] at N"]
    values = [sr_ann, sr0_ann]
    if sr0_neff_ann is not None:
        labels.append("E[max] at N_eff")
        values.append(sr0_neff_ann)
    bars = ax.bar(labels, values)
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_ylabel("annualised Sharpe")
    ax.set_title("Real-data winner vs luck benchmark")
    for b, v in zip(bars, values, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom")
    return _save(fig, path)


def plot_sensitivity(
    cost_bps: list[float],
    best_sr: list[float],
    dsr: list[float],
    path: Path,
) -> Path:
    """F6: sensitivity of best Sharpe and DSR to cost."""
    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(cost_bps, best_sr, "o-", color="tab:blue", label="best Sharpe")
    ax1.set_xlabel("cost (bps)")
    ax1.set_ylabel("best annualised Sharpe", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(cost_bps, dsr, "s--", color="tab:red", label="DSR")
    ax2.set_ylabel("DSR", color="tab:red")
    ax2.set_ylim(-0.05, 1.05)
    ax1.set_title("Sensitivity to trading cost")
    return _save(fig, path)


def plot_price_paths(real_prices: np.ndarray, fake_prices: np.ndarray, path: Path) -> Path:
    """F1: real vs fake price paths."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(real_prices, label="real", linewidth=1)
    ax.plot(fake_prices, label="fake", linewidth=1, alpha=0.8)
    ax.set_xlabel("bar")
    ax.set_ylabel("normalised price")
    ax.set_title("Real vs fake price path")
    ax.legend()
    return _save(fig, path)
