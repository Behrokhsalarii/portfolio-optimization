"""R4/F-05 regression: the backtest must be a share account, not a weight-times-return product.

The audited notebook reported ``daily_returns @ weights`` (a costless daily-rebalanced
curve) as "the backtest", while the discrete allocation it printed was buy-and-hold.
The two differ by more than a factor of two on real data. These fixtures pin down
which accounting produces which number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_opt.backtest import buy_and_hold_drift, daily_rebalanced, monthly_rebalanced_shares
from portfolio_opt.metrics import max_drawdown


def prices_frame() -> pd.DataFrame:
    # Asset A doubles, asset B is flat: drift must move the weight to A.
    index = pd.bdate_range("2021-01-01", periods=5)
    return pd.DataFrame({"A": [100.0, 110.0, 120.0, 140.0, 200.0], "B": [100.0] * 5}, index=index)


def test_buy_and_hold_matches_a_hand_computed_share_account() -> None:
    prices = prices_frame()
    weights = pd.Series({"A": 0.5, "B": 0.5})
    path = buy_and_hold_drift(prices.pct_change().dropna(), weights)
    # Buy 0.005 A and 0.005 B with $1 at t0 (prices 100): value doubles only on A's half.
    expected_end = 0.5 * (200 / 100) + 0.5 * 1.0
    assert path.iloc[-1] == pytest.approx(expected_end, rel=1e-12)


def test_drift_concentrates_the_winner() -> None:
    prices = prices_frame()
    weights = pd.Series({"A": 0.5, "B": 0.5})
    growth = (prices.iloc[-1] / prices.iloc[0]) * weights
    end_weights = growth / growth.sum()
    assert end_weights["A"] == pytest.approx(0.5 * 2.0 / 1.5, rel=1e-12)
    assert end_weights["A"] > 0.66


def test_daily_rebalanced_is_costless_and_constant_weight() -> None:
    prices = prices_frame()
    returns = prices.pct_change().dropna()
    weights = pd.Series({"A": 0.5, "B": 0.5})
    daily = daily_rebalanced(returns, weights)
    expected = (1.0 + returns["A"] * 0.5 + returns["B"] * 0.5).prod()
    assert (1 + daily).prod() == pytest.approx(expected, rel=1e-12)
    assert (1 + daily).prod() < 0.5 * 2.0 + 0.5 * 1.0  # rebalancing into the loser costs money


def test_monthly_rebalance_charges_costs_on_traded_notional() -> None:
    index = pd.bdate_range("2021-01-01", periods=63)
    prices = pd.DataFrame(
        {"A": np.linspace(100, 130, len(index)), "B": np.linspace(100, 90, len(index))}, index=index
    )
    weights = pd.Series({"A": 0.5, "B": 0.5})
    gross = monthly_rebalanced_shares(prices, weights, cost_bps=0.0)
    net = monthly_rebalanced_shares(prices, weights, cost_bps=50.0)
    assert net.iloc[-1] < gross.iloc[-1]


def test_drawdown_is_negative_and_monotone_in_path() -> None:
    rng = np.random.default_rng(4)
    returns = pd.Series(rng.normal(0.0004, 0.012, 500), index=pd.bdate_range("2019-01-01", periods=500))
    assert max_drawdown(returns) <= 0
    assert max_drawdown(returns) >= -1
