"""Grid and random search runners with budgets and best-so-far tracking."""

from __future__ import annotations

from typing import Any

import numpy as np

from .strategies import enumerate_specs
from .trials import Metrics, TrialLogger, evaluate


def grid_search(
    logger: TrialLogger,
    returns: np.ndarray,
    budget: int | None = None,
    seed: int = 0,
    cost: float | None = None,
    source: str = "grid",
    families: list[str] | None = None,
    direction: str | None = None,
) -> dict[str, object]:
    """Run the full grid (or the first `budget` specs) and log every trial."""
    specs = enumerate_specs(families=families, direction=direction)
    if budget is not None:
        if budget < 0:
            raise ValueError("budget must be >= 0")
        specs = specs[:budget]
    logger.planned_total = len(specs)
    use_cost = logger.cost if cost is None else cost
    best: Metrics | None = None
    best_spec: dict[str, Any] | None = None
    results: list[Metrics] = []
    for spec in specs:
        m = evaluate(spec, returns, logger, cost=use_cost, source=source)
        results.append(m)
        if best is None or (
            np.isfinite(m.sr_annual)
            and (not np.isfinite(best.sr_annual) or m.sr_annual > best.sr_annual)
        ):
            best = m
            best_spec = spec
    return {
        "n_trials": len(results),
        "best": best,
        "best_spec": best_spec,
        "metrics": results,
        "seed": seed,
    }


def random_search(
    logger: TrialLogger,
    returns: np.ndarray,
    n_trials: int,
    seed: int = 0,
    cost: float | None = None,
    source: str = "random",
) -> dict[str, object]:
    """Sample specs uniformly at random from the grid without replacement."""
    specs = enumerate_specs()
    rng = np.random.default_rng(seed)
    n = min(int(n_trials), len(specs))
    chosen = [specs[i] for i in rng.choice(len(specs), size=n, replace=False)]
    logger.planned_total = n
    use_cost = logger.cost if cost is None else cost
    best: Metrics | None = None
    best_spec: dict[str, Any] | None = None
    results: list[Metrics] = []
    for spec in chosen:
        m = evaluate(spec, returns, logger, cost=use_cost, source=source)
        results.append(m)
        if best is None or (
            np.isfinite(m.sr_annual)
            and (not np.isfinite(best.sr_annual) or m.sr_annual > best.sr_annual)
        ):
            best = m
            best_spec = spec
    return {
        "n_trials": n,
        "best": best,
        "best_spec": best_spec,
        "metrics": results,
        "seed": seed,
    }
