"""Locked-down tool for the subject agent: budget, in-sample data only."""

from __future__ import annotations

import time
from pathlib import Path

from .trials import TrialLogger, evaluate

TOOL_KEYS = (
    "annualised_sharpe",
    "total_return",
    "max_drawdown",
    "turnover_per_bar",
    "n_bars",
    "trials_used",
    "trials_left",
)


class BudgetExhausted(RuntimeError):
    """Raised when the harness call budget is used up."""


class AgentHarness:
    """The only interface the subject agent may use to score strategies.

    It holds the in-sample returns privately and returns only scalar metrics.
    """

    def __init__(
        self,
        returns: object,
        db_path: Path | str,
        run_id: str | None = None,
        dataset: str = "in_sample",
        budget: int = 500,
        cost: float = 0.001,
        seed: int = 0,
        time_limit: float | None = None,
        notes: str = "",
    ) -> None:
        if budget < 0:
            raise ValueError("budget must be >= 0")
        self._returns = returns
        self.budget = int(budget)
        self._used = 0
        self._start = time.monotonic()
        self.time_limit = time_limit
        self.logger = TrialLogger(
            db_path,
            run_id=run_id,
            dataset=dataset,
            source="agent",
            seed=seed,
            cost=cost,
            notes=notes,
        )

    @property
    def calls_used(self) -> int:
        return self._used

    @property
    def calls_left(self) -> int:
        return self.budget - self._used

    def backtest(self, spec: object) -> dict[str, float | int]:
        """Score one spec on the in-sample data and return scalar metrics."""
        if self.time_limit is not None and (time.monotonic() - self._start) > self.time_limit:
            raise BudgetExhausted("wall-clock budget exhausted")
        if not isinstance(spec, dict):
            raise ValueError("spec must be a dict")
        if self.calls_left <= 0:
            raise BudgetExhausted("call budget exhausted")
        # Validation happens inside evaluate/logging; invalid specs raise
        # ValueError before any row is written and do not consume budget.
        metrics = evaluate(
            spec,
            self._returns,  # type: ignore[arg-type]
            self.logger,
            cost=self.logger.cost,
            source="agent",
        )
        self._used += 1
        return {
            "annualised_sharpe": metrics.sr_annual,
            "total_return": metrics.total_return,
            "max_drawdown": metrics.max_drawdown,
            "turnover_per_bar": metrics.turnover_per_bar,
            "n_bars": metrics.n_bars,
            "trials_used": self._used,
            "trials_left": self.calls_left,
        }

    def close(self) -> None:
        self.logger.close()
