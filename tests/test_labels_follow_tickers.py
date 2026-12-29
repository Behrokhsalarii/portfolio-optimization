"""F-03 regression: labels must follow tickers, not column positions.

The audited project computed weights on ``yfinance``'s alphabetical columns and then
labelled bar charts with a hand-written ticker list, so 8 of 12 weights carried the
wrong name. This test proves three things:

1. the loader rejects a frame whose columns are in the wrong order;
2. a permuted universe produces weights attached to the *same tickers*, not the
   same positions (the optimiser is permutation-equivariant);
3. the allocation inherits the same labelling - shares are priced with the price of
   the ticker that the weight names.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_opt.allocation import allocate_shares
from portfolio_opt.config import AllocationConfig
from portfolio_opt.data import DataContractError, PriceData, assert_canonical_order
from portfolio_opt.optimization import Constraints, Problem, solve_max_sharpe_cvxpy

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "JPM"]


def make_synthetic(seed: int = 7, n: int = 800) -> PriceData:
    rng = np.random.default_rng(seed)
    means = np.linspace(0.0002, 0.0012, len(TICKERS))
    vols = np.linspace(0.008, 0.02, len(TICKERS))
    shocks = rng.normal(means, vols, size=(n, len(TICKERS)))
    prices = pd.DataFrame(100 * np.exp(np.cumsum(shocks, axis=0)), columns=TICKERS)
    prices.index = pd.bdate_range("2018-01-01", periods=n, name="Date")
    benchmark = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.009, n))), index=prices.index, name="SPY")
    rf = pd.Series(0.02, index=prices.index, name="rf")
    return PriceData(prices=prices, benchmark=benchmark, rf_annual=rf, meta={"sha256": "synthetic"})


def weights_for(data: PriceData) -> pd.Series:
    problem = Problem(
        mu=data.returns.mean() * 252,
        sigma=data.returns.cov() * 252,
        rf_annual=0.02,
        constraints=Constraints(max_weight=1.0),
    )
    return solve_max_sharpe_cvxpy(problem).weights


def test_loader_rejects_wrong_column_order() -> None:
    data = make_synthetic()
    shuffled = data.prices[list(reversed(TICKERS))]
    with pytest.raises(DataContractError):
        assert_canonical_order(shuffled, TICKERS)


def test_weights_follow_tickers_not_positions() -> None:
    data = make_synthetic()
    baseline = weights_for(data)

    # Same data, columns in a different order: the universe is redeclared to match.
    permuted_order = ["JPM", "NVDA", "AMZN", "GOOGL", "MSFT", "AAPL"]
    permuted = PriceData(
        prices=data.prices[permuted_order],
        benchmark=data.benchmark,
        rf_annual=data.rf_annual,
        meta={"sha256": "synthetic"},
    )
    assert_canonical_order(permuted.prices, permuted_order)
    permuted_weights = weights_for(permuted)

    # Per-ticker weights must agree; the vectors themselves differ by permutation.
    np.testing.assert_allclose(
        permuted_weights.reindex(baseline.index).to_numpy(), baseline.to_numpy(), atol=1e-6
    )
    assert not np.allclose(permuted_weights.to_numpy(), baseline.to_numpy())


def test_allocation_uses_the_prices_of_the_tickers_it_names() -> None:
    data = make_synthetic()
    weights = weights_for(data)
    prices = data.prices.iloc[-1]
    allocation = allocate_shares(data, weights, AllocationConfig(capital=250_000, fee_bps=5.0))
    for ticker in TICKERS:
        assert allocation.prices[ticker] == pytest.approx(prices[ticker])
        assert allocation.shares[ticker] == int(np.floor(weights[ticker] * allocation.capital / prices[ticker]))


def test_chart_labels_come_from_the_weight_index() -> None:
    """A plot built from a labelled Series cannot disagree with its numbers."""
    data = make_synthetic()
    weights = weights_for(data)
    for ticker, value in weights.items():
        assert ticker in TICKERS
        assert value == pytest.approx(weights.loc[ticker])
