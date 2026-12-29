"""F-01 regression: the CAPM equal-weight-proxy trap must be detected, and the
explicit-market path must be the only shipped route.

PyPortfolioOpt's ``capm_return`` without ``market_prices`` uses the equally-weighted
portfolio of the same assets as the "market". Algebraically that makes
``mu_i - rf`` proportional to ``(Sigma @ 1)_i``, so the maximum-Sharpe weights are
equal weight *by construction*. The original project shipped that as a
"cross-validated" result. Here it is a documented negative control.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_opt.estimation import (
    capm_expected_returns,
    capm_expected_returns_equal_weight_proxy,
    ew_proxy_identity_ratio,
    sigma_sample,
)
from portfolio_opt.optimization import Constraints, Problem, solve_max_sharpe_cvxpy

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "JPM"]


@pytest.fixture
def returns() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    means = np.linspace(0.0003, 0.0013, len(TICKERS))
    common = rng.normal(0.0005, 0.009, size=(900, 1))
    idio = rng.normal(0, 0.01, size=(900, len(TICKERS)))
    frame = pd.DataFrame(common + idio + means, columns=TICKERS)
    frame.index = pd.bdate_range("2017-01-02", periods=900, name="Date")
    return frame


def market_returns(returns: pd.DataFrame) -> pd.Series:
    rng = np.random.default_rng(23)
    return pd.Series(rng.normal(0.0006, 0.009, len(returns)), index=returns.index, name="SPY")


def test_capm_requires_an_explicit_market(returns: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="explicit market"):
        capm_expected_returns(returns, None, 0.02)  # type: ignore[arg-type]


def test_ew_proxy_identity_is_exactly_proportional(returns: pd.DataFrame) -> None:
    mu, diagnostics = capm_expected_returns_equal_weight_proxy(returns, rf_annual=0.02)
    identity = ew_proxy_identity_ratio(mu, sigma_sample(returns), 0.02)
    assert identity["is_proportional"], identity
    assert identity["cv"] < 1e-12
    assert diagnostics["label"].startswith("NEGATIVE CONTROL")


def test_ew_proxy_forces_equal_weight(returns: pd.DataFrame) -> None:
    mu, _ = capm_expected_returns_equal_weight_proxy(returns, rf_annual=0.02)
    problem = Problem(mu=mu, sigma=sigma_sample(returns), rf_annual=0.02, constraints=Constraints(max_weight=1.0))
    weights = solve_max_sharpe_cvxpy(problem).weights
    equal = np.full(len(TICKERS), 1.0 / len(TICKERS))
    assert np.abs(weights.to_numpy() - equal).sum() < 1e-6


def test_explicit_market_breaks_the_identity(returns: pd.DataFrame) -> None:
    market = market_returns(returns)
    mu, diagnostics = capm_expected_returns(returns, market, rf_annual=0.02)
    identity = ew_proxy_identity_ratio(mu, sigma_sample(returns), 0.02)
    assert not identity["is_proportional"]
    assert identity["cv"] > 1e-3
    assert diagnostics["market_mu"] > 0
    # And the weights are no longer equal weight.
    problem = Problem(mu=mu, sigma=sigma_sample(returns), rf_annual=0.02, constraints=Constraints(max_weight=1.0))
    weights = solve_max_sharpe_cvxpy(problem).weights
    assert np.abs(weights.to_numpy() - 1.0 / len(TICKERS)).sum() > 1e-3


def test_pypfopt_default_reproduces_the_trap(returns: pd.DataFrame) -> None:
    """PyPortfolioOpt's own default (no ``market_prices``) lands on ~equal weight.

    The library builds its proxy market from the equally-weighted *price* series, so
    the identity is approximate rather than exact - but the conclusion is the same:
    the "optimised" weights are equal weight to within a fraction of a percentage
    point, for any data set. The original project shipped this as a result.
    """
    from pypfopt import EfficientFrontier, expected_returns, risk_models

    prices = (1.0 + returns).cumprod() * 100
    library_mu = expected_returns.capm_return(prices, risk_free_rate=0.02)
    sigma = risk_models.CovarianceShrinkage(prices, frequency=252).ledoit_wolf()
    ef = EfficientFrontier(library_mu, sigma, weight_bounds=(0, 1))
    ef.max_sharpe(risk_free_rate=0.02)
    weights = pd.Series(ef.weights, index=ef.tickers).reindex(TICKERS)
    equal = np.full(len(TICKERS), 1.0 / len(TICKERS))
    assert np.abs(weights.to_numpy() - equal).sum() < 0.02, weights

    own_mu, _ = capm_expected_returns_equal_weight_proxy(returns, rf_annual=0.02)
    # Same order of magnitude, same direction; the constructions differ only in
    # whether the proxy market is built from prices or from returns.
    assert np.corrcoef(library_mu.reindex(TICKERS).to_numpy(), own_mu.to_numpy())[0, 1] > 0.99
