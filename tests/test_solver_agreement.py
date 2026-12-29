"""R1/E3: solvers must agree on *identical* inputs.

Two different estimator problems producing different weights is expected - that is
E1/E2. Two different solvers producing different weights for the *same* problem is a
bug, and the tolerance is asserted here (L1 < 1e-3) rather than reported in prose.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_opt.optimization import (
    Constraints,
    Problem,
    cross_validate,
    min_volatility_cross_validate,
    solve_max_sharpe_cvxpy,
    solve_max_sharpe_pypfopt,
    solve_max_sharpe_slsqp,
    solve_min_volatility_cvxpy,
    solve_min_volatility_slsqp,
)


def make_problem(seed: int = 3, n_assets: int = 6, cap: float = 0.4) -> Problem:
    rng = np.random.default_rng(seed)
    tickers = [f"A{i}" for i in range(n_assets)]
    mu = pd.Series(rng.uniform(0.04, 0.16, n_assets), index=tickers)
    loadings = rng.normal(size=(n_assets, 2))
    sigma = loadings @ loadings.T * 0.02 + np.diag(rng.uniform(0.01, 0.03, n_assets))
    sigma = pd.DataFrame(sigma, index=tickers, columns=tickers)
    return Problem(mu=mu, sigma=sigma, rf_annual=0.02, constraints=Constraints(max_weight=cap))


def test_three_solvers_agree_on_the_same_inputs() -> None:
    problem = make_problem()
    payload = cross_validate(problem, n_starts=6, seed=0)
    assert payload["passed"], payload["pairwise"]
    for pair, distance in payload["pairwise"].items():
        assert distance["l1"] < 1e-3, (pair, distance)
        assert distance["max_abs"] < 1e-3, (pair, distance)
    assert max(payload["objectives"].values()) - min(payload["objectives"].values()) < 1e-6


def test_min_variance_agreement() -> None:
    problem = make_problem(seed=5)
    payload = min_volatility_cross_validate(problem)
    assert payload["passed"], payload["distance"]


def test_multi_start_finds_the_same_optimum_as_a_single_good_start() -> None:
    problem = make_problem(seed=8)
    many = solve_max_sharpe_slsqp(problem, n_starts=8, seed=1)
    cvx = solve_max_sharpe_cvxpy(problem)
    assert abs(many.objective - cvx.objective) < 1e-6
    assert many.distance(cvx)["l1"] < 1e-3
    assert many.extra["objective_spread_across_starts"] < 1e-6


def test_solvers_respect_constraints() -> None:
    problem = make_problem(seed=2, cap=0.30)
    for result in (
        solve_max_sharpe_slsqp(problem, n_starts=4, seed=0),
        solve_max_sharpe_cvxpy(problem),
        solve_max_sharpe_pypfopt(problem),
        solve_min_volatility_slsqp(problem, n_starts=2, seed=0),
        solve_min_volatility_cvxpy(problem),
    ):
        w = result.weights.to_numpy()
        assert np.isclose(w.sum(), 1.0, atol=1e-8)
        assert (w <= 0.30 + 1e-7).all()
        assert (w >= -1e-9).all()
        assert result.success


def test_infeasible_constraints_are_rejected() -> None:
    with pytest.raises(ValueError, match="infeasible"):
        make_problem(n_assets=6, cap=0.10)
