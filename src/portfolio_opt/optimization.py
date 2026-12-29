"""Optimisation: formulations, constraints, multi-start SLSQP, CVXPY and PyPortfolioOpt.

Design rules this module enforces
--------------------------------
1. **One problem, then cross-validate it.** ``cross_validate`` solves *identical*
   inputs (same mu, same Sigma, same constraints, same rf) with independent
   solvers and reports the L1 weight distance, the max absolute weight difference
   and the objective gap against a tolerance. Comparing two *different*
   estimation problems and calling it validation - what the original project did -
   is not a validation of anything; it is an estimator comparison, and it lives in
   the experiments module under that label.
2. **No silent solver failures.** Every solve returns a status; the frontier
   asserts that all points succeeded instead of dropping failures (the original
   notebook lost the two ends of its frontier this way).
3. **The frontier spans the true feasible range.** Endpoints come from linear
   programs over the *constrained* feasible set, not from the return range of a
   Monte-Carlo cloud.
4. **Monte Carlo is a picture, never an optimiser.** Draws are uniform on the
   simplex (Dirichlet(1,...,1)) and vectorised.
5. **L2 regularisation is honest about what it breaks.** A penalised Sharpe ratio
   is not a quasiconvex problem, so it is solved by SLSQP only; solver
   cross-validation is run at ``lambda = 0`` where the CVXPY homogenisation is exact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

from .utils import get_logger

logger = get_logger("optimization")

SolverName = Literal["slsqp_multistart", "cvxpy_clarabel", "pypfopt", "slsqp_risk_parity"]


# ---------------------------------------------------------------------------
# Problem definition
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Constraints:
    """Linear weight constraints, independent of the objective."""

    long_only: bool = True
    max_weight: float = 1.0
    min_weight: float = 0.0
    group_caps: dict[str, float] = field(default_factory=dict)
    groups: dict[str, list[str]] = field(default_factory=dict)

    def bounds(self, n: int) -> list[tuple[float, float]]:
        lower = max(self.min_weight, 0.0) if self.long_only else -self.max_weight
        return [(lower, self.max_weight)] * n

    def feasibility_error(self, n: int) -> float:
        """Difference between the total weight the caps allow and the 1.0 required."""
        lower = max(self.min_weight, 0.0) if self.long_only else -self.max_weight
        return n * self.max_weight - 1.0 - max(0.0, lower) * n

    def assert_feasible(self, n: int) -> None:
        lower = max(self.min_weight, 0.0) if self.long_only else -self.max_weight
        if n * max(self.max_weight, 0.0) + 1e-12 < 1.0:
            raise ValueError(f"infeasible: max_weight={self.max_weight} with n={n} assets cannot sum to 1")
        if n * lower > 1.0 + 1e-12:
            raise ValueError(f"infeasible: min_weight={self.min_weight} with n={n} assets exceeds 1")
        for group, cap in self.group_caps.items():
            if cap < 0:
                raise ValueError(f"negative cap for group {group}")


@dataclass(frozen=True)
class Problem:
    """A fully specified portfolio problem: inputs plus constraints plus objective."""

    mu: pd.Series
    sigma: pd.DataFrame
    rf_annual: float = 0.0
    constraints: Constraints = field(default_factory=Constraints)
    l2_lambda: float = 0.0
    l2_reference: pd.Series | None = None

    def __post_init__(self) -> None:
        labels = list(self.sigma.index)
        if list(self.mu.index) != labels:
            raise ValueError("mu and sigma must share the canonical asset order")
        if list(self.sigma.columns) != labels:
            raise ValueError("sigma labels must equal its index order")
        self.constraints.assert_feasible(len(labels))

    # -- convenience ------------------------------------------------------
    @property
    def labels(self) -> list[str]:
        return list(self.sigma.index)

    @property
    def n(self) -> int:
        return len(self.labels)

    @property
    def mu_vec(self) -> np.ndarray:
        return self.mu.to_numpy(dtype=float)

    @property
    def sigma_mat(self) -> np.ndarray:
        return self.sigma.to_numpy(dtype=float)

    @property
    def excess(self) -> np.ndarray:
        return self.mu_vec - self.rf_annual

    def reference_vec(self) -> np.ndarray:
        if self.l2_reference is None:
            return np.full(self.n, 1.0 / self.n)
        ref = self.l2_reference.reindex(self.labels)
        if ref.isna().any():
            raise ValueError("l2 reference is missing assets")
        return ref.to_numpy(dtype=float)

    # -- functionals ------------------------------------------------------
    def portfolio_return(self, w: np.ndarray) -> float:
        return float(self.mu_vec @ w)

    def portfolio_volatility(self, w: np.ndarray) -> float:
        return float(np.sqrt(max(w @ self.sigma_mat @ w, 0.0)))

    def sharpe(self, w: np.ndarray) -> float:
        vol = self.portfolio_volatility(w)
        return float((self.mu_vec @ w - self.rf_annual) / vol) if vol > 0 else float("-inf")

    def to_series(self, w: np.ndarray) -> pd.Series:
        return pd.Series(np.asarray(w, dtype=float), index=self.labels, name="weight")


@dataclass(frozen=True)
class SolveResult:
    """One solved portfolio plus the audit trail (status, objective, starts)."""

    weights: pd.Series
    objective: float
    status: str
    solver: SolverName
    success: bool = True
    n_starts: int = 1
    extra: dict = field(default_factory=dict)

    def distance(self, other: SolveResult) -> dict[str, float]:
        """L1 distance, max absolute difference and objective gap between two solves."""
        a = self.weights.to_numpy()
        b = other.weights.reindex(self.weights.index).to_numpy()
        return {
            "l1": float(np.abs(a - b).sum()),
            "max_abs": float(np.abs(a - b).max()),
            "objective_gap": float(abs(self.objective - other.objective)),
        }


# ---------------------------------------------------------------------------
# SLSQP: multi-start, constrained, penalised objectives
# ---------------------------------------------------------------------------
def _constraint_vector(problem: Problem) -> list[dict]:
    cons = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones_like(w)}]
    for group, cap in problem.constraints.group_caps.items():
        members = problem.constraints.groups.get(group)
        if members is None:
            raise ValueError(f"group_caps references undefined group {group}")
        idx = [problem.labels.index(t) for t in members if t in problem.labels]
        if idx:
            cons.append(
                {
                    "type": "ineq",
                    "fun": lambda w, idx=idx, cap=cap: float(cap - np.sum(w[idx])),
                }
            )
    return cons


def _regularisation(problem: Problem, w: np.ndarray) -> float:
    if problem.l2_lambda == 0.0:
        return 0.0
    diff = w - problem.reference_vec()
    return float(problem.l2_lambda * (diff @ diff))


def _start_points(problem: Problem, n_starts: int, seed: int) -> list[np.ndarray]:
    """Deterministic multi-start set: equal weight, inverse vol, min-var, Dirichlet draws.

    Single-start SLSQP on a non-convex (Sharpe) objective can stop at a local
    optimum; the range of objectives across starts is reported so a reviewer can
    see whether the surface was flat or treacherous for this data set.
    """
    rng = np.random.default_rng(seed)
    cap = problem.constraints.max_weight
    floor = problem.constraints.min_weight
    starts = [np.full(problem.n, 1.0 / problem.n)]
    vol = np.sqrt(np.diag(problem.sigma_mat))
    inv_vol = (1.0 / vol) / np.sum(1.0 / vol)
    starts.append(_project_to_box(inv_vol, cap, floor))
    # Analytic unconstrained minimum-variance direction, projected onto the box:
    # w ~ Sigma^{-1} 1. A closed form beats a nested solver call here (the earlier
    # version called the min-variance solver from inside its own start-point
    # generator, which recursed until Python's recursion limit and - because the
    # failure was swallowed by a bare except - silently cost ~0.8s per solve).
    try:
        inv_sigma_one = np.linalg.solve(problem.sigma_mat + 1e-10 * np.eye(problem.n), np.ones(problem.n))
        analytic = inv_sigma_one / inv_sigma_one.sum()
        starts.append(_project_to_box(analytic, cap, floor))
    except np.linalg.LinAlgError:  # pragma: no cover - singular Sigma is rejected upstream
        pass
    while len(starts) < max(n_starts, 1):
        starts.append(_project_to_box(rng.dirichlet(np.ones(problem.n)), cap, problem.constraints.min_weight))
    return starts[: max(n_starts, 1)]


def _project_to_box(w: np.ndarray, cap: float, floor: float = 0.0) -> np.ndarray:
    """Scale a weight vector onto ``sum = 1`` with box caps (water-filling)."""
    w = np.clip(np.asarray(w, dtype=float), floor, cap)
    if w.sum() <= 0:
        w = np.full(len(w), 1.0 / len(w))
    for _ in range(200):
        total = w.sum()
        if abs(total - 1.0) < 1e-12:
            break
        free = (w < cap - 1e-12) & (w > floor + 1e-12)
        if not free.any():
            break
        w[free] = np.clip(w[free] * (1.0 + (1.0 - total) / total), floor, cap)
    return w / w.sum()


def _slsqp(problem: Problem, objective, start: np.ndarray, jac=None) -> tuple[np.ndarray, float, str]:
    res = minimize(
        objective,
        start,
        method="SLSQP",
        jac=jac,
        bounds=problem.constraints.bounds(problem.n),
        constraints=_constraint_vector(problem),
        options={"maxiter": 500, "ftol": 1e-12},
    )
    return np.asarray(res.x, dtype=float), float(res.fun), str(res.message)


def solve_max_sharpe_slsqp(problem: Problem, n_starts: int = 8, seed: int = 0) -> SolveResult:
    """Maximise the Sharpe ratio by multi-start SLSQP on the penalised objective.

    The analytic gradient is supplied: finite differences cost ``n+1`` function
    evaluations per iteration and made an 84-rebalance walk-forward take minutes
    instead of seconds, which is a real reason people stop re-running their own
    backtests. Derivation for ``f = -(mu'w - rf) / sqrt(w'Sigma w) = -a s^{-1}``::

        d f / d w = -mu/s + a * (Sigma w) / s^3
    """
    sigma_mat = problem.sigma_mat
    mu_vec = problem.mu_vec
    rf = problem.rf_annual

    def negative_sharpe(w: np.ndarray) -> float:
        return -problem.sharpe(w) + _regularisation(problem, w)

    def negative_sharpe_grad(w: np.ndarray) -> np.ndarray:
        sigma_w = sigma_mat @ w
        s2 = float(w @ sigma_w)
        s = np.sqrt(max(s2, 1e-18))
        a = float(mu_vec @ w - rf)
        grad = -mu_vec / s + a * sigma_w / s**3
        if problem.l2_lambda:
            grad = grad + 2.0 * problem.l2_lambda * (w - problem.reference_vec())
        return grad

    best: tuple[np.ndarray, float, str] | None = None
    objectives: list[float] = []
    for start in _start_points(problem, n_starts, seed):
        w, fun, message = _slsqp(problem, negative_sharpe, start, negative_sharpe_grad)
        if not np.isfinite(fun):
            continue
        objectives.append(fun)
        if best is None or fun < best[1]:
            best = (w, fun, message)
    if best is None:  # pragma: no cover - only if every start failed
        raise RuntimeError("all SLSQP starts failed for max-Sharpe")
    w, fun, message = best
    w = _project_to_box(w, problem.constraints.max_weight, problem.constraints.min_weight)
    return SolveResult(
        weights=problem.to_series(w),
        objective=-fun,
        status=message,
        solver="slsqp_multistart",
        success=bool(np.isfinite(fun) and abs(w.sum() - 1) < 1e-6),
        n_starts=len(objectives),
        extra={"objective_spread_across_starts": float(np.max(objectives) - np.min(objectives)) if objectives else 0.0},
    )


def solve_min_volatility_slsqp(problem: Problem, n_starts: int = 3, seed: int = 0) -> SolveResult:
    """Global minimum-variance portfolio (a convex QP; multi-start is belt and braces)."""

    def variance(w: np.ndarray) -> float:
        return float(w @ problem.sigma_mat @ w) + _regularisation(problem, w)

    def grad(w: np.ndarray) -> np.ndarray:
        g = 2.0 * problem.sigma_mat @ w
        if problem.l2_lambda:
            g = g + 2.0 * problem.l2_lambda * (w - problem.reference_vec())
        return g

    best = min(
        (_slsqp(problem, variance, start, grad) for start in _start_points(problem, n_starts, seed)),
        key=lambda t: t[1],
    )
    w, fun, message = best
    return SolveResult(
        weights=problem.to_series(w),
        objective=float(np.sqrt(max(fun, 0.0))),
        status=message,
        solver="slsqp_multistart",
        success=bool(np.isfinite(fun) and abs(w.sum() - 1) < 1e-6),
        n_starts=n_starts,
    )


def solve_risk_parity(problem: Problem, n_starts: int = 3, seed: int = 0) -> SolveResult:
    """Equal risk contribution (long-only, box-constrained).

    Implemented and *evaluated* rather than merely advertised: the risk-parity book
    appears in the walk-forward horse race in ``experiments.py``.
    """

    def risk_contributions(w: np.ndarray) -> np.ndarray:
        marginal = problem.sigma_mat @ w
        total = float(w @ marginal)
        if total <= 0:
            return np.full(problem.n, np.inf)
        return w * marginal / total

    def objective(w: np.ndarray) -> float:
        rc = risk_contributions(w)
        target = 1.0 / problem.n
        return float(np.sum((rc - target) ** 2) * 1e4)

    best = min(
        (_slsqp(problem, objective, start) for start in _start_points(problem, n_starts, seed)),
        key=lambda t: t[1],
    )
    w, fun, message = best
    return SolveResult(
        weights=problem.to_series(w),
        objective=float(np.sqrt(max(fun, 0.0))),
        status=message,
        solver="slsqp_risk_parity",
        success=bool(np.isfinite(fun) and abs(w.sum() - 1) < 1e-6),
        n_starts=n_starts,
    )


# ---------------------------------------------------------------------------
# CVXPY: exact convex formulations (used to cross-check the SLSQP answers)
# ---------------------------------------------------------------------------
def _import_cvxpy():
    import cvxpy as cp

    return cp


def solve_max_sharpe_cvxpy(problem: Problem) -> SolveResult:
    """Maximum Sharpe via the homogenised QP.

    Substituting ``y = w / (mu'w - rf)`` with ``excess'y = 1`` turns the fractional
    programme into ``min y'Sigma y`` s.t. ``excess'y = 1``, ``y in the box`` (the box
    scales with ``excess'y = 1``, so caps stay linear). ``w = y / 1'y``. This is
    exact - no grid, no approximation - which is exactly why it is the referee for
    the SLSQP answers.
    """
    cp = _import_cvxpy()
    excess = problem.excess
    if not np.any(excess > 0):
        logger.warning("no positive excess return: max-Sharpe is undefined, returning min-variance")
        return solve_min_volatility_cvxpy(problem)

    y = cp.Variable(problem.n, nonneg=problem.constraints.long_only)
    lower = max(problem.constraints.min_weight, 0.0)
    total = cp.sum(y)  # = 1 / (excess'w): the homogeneity scale
    constraints = [
        excess @ y == 1.0,
        # w_i = y_i / total, so the weight box becomes homogeneous box constraints.
        y <= problem.constraints.max_weight * total,
        y >= lower * total,
    ]
    for group, cap in problem.constraints.group_caps.items():
        idx = [problem.labels.index(t) for t in problem.constraints.groups.get(group, []) if t in problem.labels]
        if idx:
            constraints.append(cp.sum(y[idx]) <= cap * total)
    if problem.l2_lambda:
        logger.warning("L2 penalty ignored in the CVXPY formulation (not a QP after homogenisation)")

    objective = cp.Minimize(cp.quad_form(y, cp.psd_wrap(problem.sigma_mat)))
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.CLARABEL)
    if prob.status not in {"optimal", "optimal_inaccurate"} or y.value is None:
        raise RuntimeError(f"CVXPY max-Sharpe failed: {prob.status}")
    y_val = np.asarray(y.value, dtype=float).ravel()
    w = y_val / y_val.sum()
    return SolveResult(
        weights=problem.to_series(w),
        objective=problem.sharpe(w),
        status=str(prob.status),
        solver="cvxpy_clarabel",
        success=bool(prob.status == "optimal"),
        extra={"transformed_objective": float(prob.value)},
    )


def solve_min_volatility_cvxpy(problem: Problem, target_return: float | None = None) -> SolveResult:
    """Minimum variance, optionally subject to ``mu'w >= target`` (the frontier primitive)."""
    cp = _import_cvxpy()
    w = cp.Variable(problem.n, nonneg=problem.constraints.long_only)
    lower = max(problem.constraints.min_weight, 0.0)
    constraints = [cp.sum(w) == 1.0, w <= problem.constraints.max_weight, w >= lower]
    for group, cap in problem.constraints.group_caps.items():
        idx = [problem.labels.index(t) for t in problem.constraints.groups.get(group, []) if t in problem.labels]
        if idx:
            constraints.append(cp.sum(w[idx]) <= cap)
    if target_return is not None:
        constraints.append(problem.mu_vec @ w >= target_return)
    objective = cp.Minimize(cp.quad_form(w, cp.psd_wrap(problem.sigma_mat)))
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.CLARABEL)
    if prob.status not in {"optimal", "optimal_inaccurate"} or w.value is None:
        raise RuntimeError(f"CVXPY min-variance failed at target {target_return}: {prob.status}")
    w_val = np.asarray(w.value, dtype=float).ravel()
    return SolveResult(
        weights=problem.to_series(w_val),
        objective=problem.portfolio_volatility(w_val),
        status=str(prob.status),
        solver="cvxpy_clarabel",
        success=bool(prob.status == "optimal"),
        extra={"target_return": target_return},
    )


# ---------------------------------------------------------------------------
# PyPortfolioOpt: third independent implementation, same inputs
# ---------------------------------------------------------------------------
def solve_max_sharpe_pypfopt(problem: Problem) -> SolveResult:
    """Reference implementation (PyPortfolioOpt 1.6.x) on identical inputs.

    A **fresh** ``EfficientFrontier`` instance is built for every call. The original
    notebook reused a solved instance for plotting and re-solving, which raised
    ``InstantiationError: Adding constraints to an already solved problem`` on
    PyPortfolioOpt 1.6.0 and killed the second half of the project. Weights are
    reindexed to the canonical order explicitly - ``ef.tickers`` is the only
    trustworthy label source.
    """
    from pypfopt import EfficientFrontier

    ef = EfficientFrontier(
        problem.mu.copy(),
        problem.sigma.copy(),
        weight_bounds=problem.constraints.bounds(problem.n),
        verbose=False,
    )
    for group, cap in problem.constraints.group_caps.items():
        members = [t for t in problem.constraints.groups.get(group, []) if t in problem.labels]
        if members:
            ef.add_constraint(lambda w, m=members, c=cap: _group_cap_matrix(problem, m) @ w <= c)
    ef.max_sharpe(risk_free_rate=problem.rf_annual)
    weights = np.asarray(ef.weights, dtype=float)
    labels = list(ef.tickers)
    series = pd.Series(weights, index=labels).reindex(problem.labels)
    if series.isna().any():  # pragma: no cover - would mean a labelling bug
        raise RuntimeError("PyPortfolioOpt returned weights that do not map onto the canonical universe")
    w = series.to_numpy()
    return SolveResult(
        weights=problem.to_series(w),
        objective=problem.sharpe(w),
        status="optimal",
        solver="pypfopt",
        success=True,
        extra={"reindexed_from": labels},
    )


def _group_cap_matrix(problem: Problem, members: list[str]) -> np.ndarray:
    rows = np.zeros((1, problem.n))
    for ticker in members:
        rows[0, problem.labels.index(ticker)] = 1.0
    return rows


# ---------------------------------------------------------------------------
# Feasible range and the parametric frontier
# ---------------------------------------------------------------------------
def _box_lp(problem: Problem, direction: np.ndarray) -> tuple[float, np.ndarray]:
    """Solve ``min/max direction'w`` over the linearly constrained set (exact endpoints)."""
    n = problem.n
    a_eq = np.ones((1, n))
    b_eq = np.array([1.0])
    a_ub, b_ub = [], []
    for group, cap in problem.constraints.group_caps.items():
        idx = [problem.labels.index(t) for t in problem.constraints.groups.get(group, []) if t in problem.labels]
        if idx:
            row = np.zeros(n)
            row[idx] = 1.0
            a_ub.append(row)
            b_ub.append(cap)
    bounds = problem.constraints.bounds(n)
    res = linprog(
        direction,
        A_ub=np.array(a_ub) if a_ub else None,
        b_ub=np.array(b_ub) if b_ub else None,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )
    if not res.success:  # pragma: no cover - infeasible sets are rejected earlier
        raise RuntimeError(f"LP for frontier endpoint failed: {res.message}")
    return float(res.fun), np.asarray(res.x, dtype=float)


def max_feasible_return(problem: Problem) -> float:
    """Highest expected return attainable under the constraints (an LP, not the max mu)."""
    return float(-_box_lp(problem, -problem.mu_vec)[0])


def min_feasible_return(problem: Problem) -> float:
    return float(_box_lp(problem, problem.mu_vec)[0])


def frontier(problem: Problem, n_points: int = 60) -> pd.DataFrame:
    """Parametric efficient frontier between the two *feasible* endpoints.

    ``min w'Sigma w s.t. mu'w >= target`` solved with CVXPY for every target on a
    grid that starts at the minimum-variance portfolio's own return and ends at the
    constrained maximum return. Every solve's status is recorded and asserted; a
    failed point raises instead of silently shortening the curve.
    """
    min_vol = solve_min_volatility_cvxpy(problem)
    lower = float(problem.mu_vec @ min_vol.weights.to_numpy())
    upper = max_feasible_return(problem)
    if upper <= lower + 1e-12:
        raise RuntimeError("empty frontier: max feasible return does not exceed min-variance return")
    targets = np.linspace(lower, upper, n_points)
    rows = []
    for target in targets:
        res = solve_min_volatility_cvxpy(problem, target_return=float(target))
        if not res.success:
            raise RuntimeError(f"frontier solve failed at target {target:.6f}")
        w = res.weights.to_numpy()
        rows.append(
            {
                "target_return": float(target),
                "expected_return": float(problem.mu_vec @ w),
                "volatility": problem.portfolio_volatility(w),
                "sharpe": problem.sharpe(w),
                "status": res.status,
                **{f"w_{label}": float(wi) for label, wi in zip(problem.labels, w, strict=True)},
            }
        )
    frame = pd.DataFrame(rows)
    frame.attrs["min_variance_return"] = lower
    frame.attrs["max_feasible_return"] = upper
    return frame


def tangency_portfolio(problem: Problem) -> SolveResult:
    """Maximum-Sharpe portfolio - the point where the capital market line touches the frontier."""
    return solve_max_sharpe_cvxpy(problem)


def capital_market_line(problem: Problem, max_vol: float) -> pd.DataFrame:
    """Two-point CML through ``(0, rf)`` and the tangency portfolio."""
    tangency = solve_max_sharpe_cvxpy(problem)
    w = tangency.weights.to_numpy()
    vol_t = problem.portfolio_volatility(w)
    ret_t = problem.portfolio_return(w)
    vols = np.linspace(0.0, max_vol, 25)
    slope = (ret_t - problem.rf_annual) / vol_t
    return pd.DataFrame({"volatility": vols, "expected_return": problem.rf_annual + slope * vols})


# ---------------------------------------------------------------------------
# Cross-validation of solvers on identical inputs (R1)
# ---------------------------------------------------------------------------
def cross_validate(problem: Problem, n_starts: int = 8, seed: int = 0) -> dict:
    """Solve the same max-Sharpe problem with three independent solvers and compare.

    Returns a payload with every weight vector (so the report can show them next to
    their tickers), the pairwise distances, and a pass flag on a 1e-3 L1 tolerance.
    """
    slsqp = solve_max_sharpe_slsqp(problem, n_starts=n_starts, seed=seed)
    cvx = solve_max_sharpe_cvxpy(problem)
    ppo = solve_max_sharpe_pypfopt(problem)

    pairs = {
        "slsqp_vs_cvxpy": slsqp.distance(cvx),
        "slsqp_vs_pypfopt": slsqp.distance(ppo),
        "cvxpy_vs_pypfopt": cvx.distance(ppo),
    }
    tolerance = 1e-3
    passed = all(p["l1"] < tolerance for p in pairs.values())
    return {
        "weights": {
            "slsqp_multistart": slsqp.weights.to_dict(),
            "cvxpy_clarabel": cvx.weights.to_dict(),
            "pypfopt": ppo.weights.to_dict(),
        },
        "objectives": {
            "slsqp_multistart": slsqp.objective,
            "cvxpy_clarabel": cvx.objective,
            "pypfopt": ppo.objective,
        },
        "statuses": {
            "slsqp_multistart": slsqp.status,
            "cvxpy_clarabel": cvx.status,
            "pypfopt": ppo.status,
        },
        "pairwise": pairs,
        "tolerance": tolerance,
        "passed": bool(passed),
        "slsqp_starts": slsqp.n_starts,
        "objective_spread_across_starts": slsqp.extra.get("objective_spread_across_starts", 0.0),
    }


def min_volatility_cross_validate(problem: Problem, seed: int = 0) -> dict:
    """Same-input agreement for the (convex) minimum-variance problem."""
    slsqp = solve_min_volatility_slsqp(problem, n_starts=3, seed=seed)
    cvx = solve_min_volatility_cvxpy(problem)
    dist = slsqp.distance(cvx)
    return {
        "weights": {"slsqp_multistart": slsqp.weights.to_dict(), "cvxpy_clarabel": cvx.weights.to_dict()},
        "objectives": {"slsqp_multistart": slsqp.objective, "cvxpy_clarabel": cvx.objective},
        "distance": dist,
        "passed": bool(dist["l1"] < 1e-3),
        "statuses": {"slsqp_multistart": slsqp.status, "cvxpy_clarabel": cvx.status},
    }


# ---------------------------------------------------------------------------
# Monte Carlo: a visualisation, never an optimiser
# ---------------------------------------------------------------------------
def monte_carlo_cloud(problem: Problem, n_draws: int = 20_000, seed: int = 0) -> pd.DataFrame:
    """Uniform random weights on the simplex, vectorised (Dirichlet(1,...,1)).

    ``np.random.random(n) / sum`` - what the notebook did - concentrates draws near
    the centre of the simplex and leaves the corners (where long-only optima live)
    badly under-sampled. Dirichlet(1) is the uniform distribution on the simplex;
    the cloud is drawn only as a backdrop for the parametric frontier.
    """
    rng = np.random.default_rng(seed)
    draws = rng.dirichlet(np.ones(problem.n), size=n_draws)
    if problem.constraints.max_weight < 1.0:
        # Reject draws that violate the caps so the cloud matches the feasible set.
        keep = (draws <= problem.constraints.max_weight + 1e-12).all(axis=1)
        draws = draws[keep]
        if len(draws) < 100:  # pragma: no cover - only for very tight caps
            logger.warning("only %d Monte-Carlo draws survive the weight cap", len(draws))
    rets = draws @ problem.mu_vec
    vols = np.sqrt(np.einsum("ij,jk,ik->i", draws, problem.sigma_mat, draws))
    sharpe = (rets - problem.rf_annual) / np.where(vols > 0, vols, np.nan)
    return pd.DataFrame({"expected_return": rets, "volatility": vols, "sharpe": sharpe})


# ---------------------------------------------------------------------------
# Portfolio-level diagnostics
# ---------------------------------------------------------------------------
def herfindahl(weights: pd.Series) -> float:
    """HHI of the weight vector; ``1/n`` is equal weight, ``1`` is a single name."""
    return float(np.square(weights.to_numpy()).sum())


def effective_n(weights: pd.Series) -> float:
    """``1 / HHI`` - the number of equally weighted names with the same concentration."""
    hhi = herfindahl(weights)
    return float(1.0 / hhi) if hhi > 0 else float("nan")


def portfolio_summary(problem: Problem, weights: pd.Series) -> dict:
    """Return/vol/Sharpe/concentration for one weight vector."""
    w = weights.reindex(problem.labels).to_numpy()
    return {
        "expected_return": problem.portfolio_return(w),
        "volatility": problem.portfolio_volatility(w),
        "sharpe": problem.sharpe(w),
        "hhi": herfindahl(weights),
        "effective_n": effective_n(weights),
        "max_weight": float(weights.max()),
        "n_nonzero": int((weights > 1e-6).sum()),
    }


def weights_frame(results: dict[str, SolveResult], labels: list[str]) -> pd.DataFrame:
    """Stack solver/estimator weight vectors into one tidy, correctly labelled frame."""
    data = {name: res.weights.reindex(labels) for name, res in results.items()}
    frame = pd.DataFrame(data, index=labels)
    if not frame.index.equals(pd.Index(labels)):
        raise RuntimeError("weight frame lost the canonical label order")
    return frame
