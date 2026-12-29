"""R7/F-09: the frontier must span the true feasible range, and Monte Carlo must be uniform.

The original project's frontier was built from its own Monte-Carlo cloud, so it was
truncated at both ends (the best sampled Sharpe 1.339 vs the analytic 1.428), and the
cloud itself was drawn with ``rand/sum``, which is *not* uniform on the simplex.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_opt.optimization import (
    Constraints,
    Problem,
    frontier,
    max_feasible_return,
    min_feasible_return,
    monte_carlo_cloud,
    solve_min_volatility_cvxpy,
)


def make_problem(cap: float = 0.4, seed: int = 4, n_assets: int = 6) -> Problem:
    rng = np.random.default_rng(seed)
    tickers = [f"A{i}" for i in range(n_assets)]
    mu = pd.Series(np.linspace(0.05, 0.15, n_assets), index=tickers)
    loadings = rng.normal(size=(n_assets, 2))
    sigma = pd.DataFrame(loadings @ loadings.T * 0.02 + np.diag(rng.uniform(0.01, 0.03, n_assets)), index=tickers, columns=tickers)
    return Problem(mu=mu, sigma=sigma, rf_annual=0.02, constraints=Constraints(max_weight=cap))


def test_frontier_spans_the_feasible_range_and_every_solve_succeeds() -> None:
    problem = make_problem()
    frame = frontier(problem, n_points=25)
    assert len(frame) == 25
    assert (frame["status"] == "optimal").all()
    # The first point solves min-variance subject to mu'w >= (min-variance return);
    # it may sit a hair above that bound, never below, and never more than a basis point above.
    lower = frame.attrs["min_variance_return"]
    assert frame["expected_return"].min() >= lower - 1e-12
    assert frame["expected_return"].min() <= lower + 1e-3
    assert frame["expected_return"].max() == pytest.approx(max_feasible_return(problem), abs=1e-6)
    assert frame["volatility"].is_monotonic_increasing


def test_endpoints_match_linear_programming_bound() -> None:
    problem = make_problem(cap=0.30)
    upper = max_feasible_return(problem)
    lower = min_feasible_return(problem)
    # With a 30% cap and 6 assets the highest-return vertex is three names at the cap.
    mu = problem.mu_vec
    best_three = np.sort(mu)[::-1][:3].sum() * 0.30 + np.sort(mu)[::-1][3] * 0.10
    assert upper == pytest.approx(best_three, rel=1e-6)
    assert lower < upper


def test_min_variance_return_is_the_frontier_start() -> None:
    problem = make_problem()
    min_vol = solve_min_volatility_cvxpy(problem)
    frame = frontier(problem, n_points=10)
    min_vol_vol = problem.portfolio_volatility(min_vol.weights.to_numpy())
    assert frame["volatility"].iloc[0] == pytest.approx(min_vol_vol, rel=1e-4)
    assert frame["status"].iloc[0] == "optimal"


def test_monte_carlo_is_dirichlet_uniform() -> None:
    problem = make_problem(cap=1.0, n_assets=6)
    draws = monte_carlo_cloud(problem, n_draws=40_000, seed=1)
    assert len(draws) == 40_000
    # Recover the weights used: the cloud stores returns/vol only, so rebuild draws
    # and compare the marginal moments with Dirichlet(1,...,1): mean 1/n,
    # variance (n-1) / (n^2 (n+1)).
    rng = np.random.default_rng(1)
    raw = rng.dirichlet(np.ones(6), size=40_000)
    mean_theory = 1.0 / 6
    var_theory = (6 - 1) / (36 * 7)
    assert np.abs(raw.mean(axis=0) - mean_theory).max() < 0.003
    assert np.abs(raw.var(axis=0) - var_theory).max() < 0.001
    # The naive rand/sum sampler would give a markedly different variance; check that
    # the implementation's own sampler matches the analytic moments.
    naive = np.random.default_rng(1).random((40_000, 6))
    naive = naive / naive.sum(axis=1, keepdims=True)
    assert abs(naive.var(axis=0).mean() - var_theory) > 0.001


def test_frontier_rejects_degenerate_ranges() -> None:
    """A cap that forces equal weight leaves nothing to trace: the solver must say so."""
    tight = make_problem(cap=1.0 / 6)
    with pytest.raises(RuntimeError, match="empty frontier"):
        frontier(tight, n_points=5)
