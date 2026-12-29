"""Strategy factories: plug an estimator + objective + constraint set into the backtest engine.

The factory returns the ``rebalance_fn`` the engine expects and keeps an audit log
of every solve (date, status, objective, condition number) so the report can show
that *all* solves succeeded instead of asserting it in prose.

Solver choice inside the factory is deliberate:

* ``l2_lambda == 0`` -> CVXPY (exact convex reformulation, fast, status returned);
* ``l2_lambda > 0``  -> multi-start SLSQP, because a penalised Sharpe ratio is not a
  quasiconvex problem and pretending otherwise is how projects acquire "validated"
  numbers that nobody can reproduce.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
import pandas as pd

from .config import Config
from .data import PriceData
from .estimation import estimate
from .optimization import (
    Constraints,
    Problem,
    SolveResult,
    solve_max_sharpe_cvxpy,
    solve_max_sharpe_slsqp,
    solve_min_volatility_cvxpy,
    solve_risk_parity,
)
from .utils import get_logger

logger = get_logger("strategies")

Objective = Literal["max_sharpe", "min_volatility", "risk_parity"]


@dataclass
class Strategy:
    """A named rebalance rule with an audit trail of every solve it performed."""

    name: str
    cfg: Config
    objective: Objective = "max_sharpe"
    mu_method: str = "capm_spy"
    sigma_method: str = "ledoit_wolf"
    constraints: Constraints = field(default_factory=Constraints)
    l2_lambda: float = 0.0
    l2_reference: str = "equal_weight"
    audit: list[dict] = field(default_factory=list)
    _previous: pd.Series | None = field(default=None, repr=False)

    def describe(self) -> dict:
        return {
            "name": self.name,
            "objective": self.objective,
            "mu": self.mu_method,
            "sigma": self.sigma_method,
            "max_weight": self.constraints.max_weight,
            "min_weight": self.constraints.min_weight,
            "l2_lambda": self.l2_lambda,
            "l2_reference": self.l2_reference,
            "solver": "cvxpy_clarabel" if self.l2_lambda == 0 else "slsqp_multistart",
        }

    # -- the rebalance rule ------------------------------------------------
    def __call__(self, date: pd.Timestamp, history: PriceData) -> pd.Series:
        estimation_cfg = replace(
            self.cfg, estimation=replace(self.cfg.estimation, mu=self.mu_method, sigma=self.sigma_method)
        )
        est = estimate(estimation_cfg, history)
        reference = None
        if self.l2_lambda and self.l2_reference == "previous" and self._previous is not None:
            reference = self._previous.reindex(est.mu.index)
        problem = Problem(
            mu=est.mu,
            sigma=est.sigma,
            rf_annual=float(history.rf_annual.mean()),
            constraints=self.constraints,
            l2_lambda=self.l2_lambda,
            l2_reference=reference,
        )
        result = solve(problem, self)
        self.audit.append(
            {
                "date": date.date().isoformat(),
                "objective_name": self.objective,
                "status": result.status,
                "success": result.success,
                "objective": result.objective,
                "n_starts": result.n_starts,
                "condition_number": float(est.diagnostics["condition_number"]),
                "n_observations": len(history.returns),
            }
        )
        weights = result.weights.reindex(history.universe)
        if weights.isna().any():  # pragma: no cover - labelling guard
            raise RuntimeError("strategy produced weights that do not map onto the universe")
        self._previous = weights
        return weights


def solve(problem: Problem, strategy: Strategy | None = None) -> SolveResult:
    """Dispatch to the solver implied by the objective and the presence of L2 penalisation."""
    objective = strategy.objective if strategy is not None else "max_sharpe"
    l2_lambda = strategy.l2_lambda if strategy is not None else problem.l2_lambda
    starts = strategy.cfg.optimization.slsqp_starts if strategy is not None else 8
    seed = strategy.cfg.project.seed if strategy is not None else 0

    if objective == "min_volatility":
        return solve_min_volatility_cvxpy(problem)
    if objective == "risk_parity":
        return solve_risk_parity(problem, n_starts=max(2, starts // 2), seed=seed)
    if l2_lambda > 0:
        return solve_max_sharpe_slsqp(problem, n_starts=starts, seed=seed)
    return solve_max_sharpe_cvxpy(problem)


def make_strategy(
    cfg: Config,
    objective: Objective | None = None,
    mu_method: str | None = None,
    sigma_method: str | None = None,
    max_weight: float | None = None,
    l2_lambda: float | None = None,
    l2_reference: str | None = None,
    name: str | None = None,
) -> Strategy:
    """Build a :class:`Strategy` from the runtime configuration, with optional overrides."""
    opt = cfg.optimization
    objective = objective or opt.objective
    mu = mu_method or cfg.estimation.mu
    sigma = sigma_method or cfg.estimation.sigma
    return Strategy(
        name=name or f"{objective}|{mu}|{sigma}|cap{opt.max_weight:.2f}|l2={opt.l2_lambda:.2f}",
        cfg=cfg,
        objective=objective,  # type: ignore[arg-type]
        mu_method=mu,
        sigma_method=sigma,
        constraints=Constraints(
            long_only=opt.long_only,
            max_weight=opt.max_weight if max_weight is None else max_weight,
            min_weight=opt.min_weight,
        ),
        l2_lambda=opt.l2_lambda if l2_lambda is None else l2_lambda,
        l2_reference=l2_reference or opt.l2_reference,
    )


def equal_weight_rebalance(date: pd.Timestamp, history: PriceData) -> pd.Series:
    """1/N on the same calendar and with the same costs as the optimiser."""
    n = history.n_assets
    return pd.Series(np.full(n, 1.0 / n), index=history.universe)


def audit_frame(strategy: Strategy) -> pd.DataFrame:
    """Every solve the strategy performed, with its status - the solver audit trail."""
    frame = pd.DataFrame(strategy.audit)
    if frame.empty:
        return frame
    frame["all_success"] = bool(frame["success"].all())
    return frame
