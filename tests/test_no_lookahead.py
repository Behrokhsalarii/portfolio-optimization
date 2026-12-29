"""R3/F-04 regression: future data must not influence a rebalance decision.

The audited backtest optimised on the full sample and then evaluated on the same
sample. Here the engine is fed only the history up to each rebalance date; this test
corrupts every price *after* a date and asserts the weight vector for that date is
bit-identical.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_opt.backtest import estimation_window, first_eligible_date
from portfolio_opt.config import Config, DataConfig, EstimationConfig, OptimizationConfig, ProjectConfig
from portfolio_opt.data import PriceData
from portfolio_opt.strategies import make_strategy

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "JPM"]


def synthetic_data(seed: int = 5, n: int = 1600) -> PriceData:
    rng = np.random.default_rng(seed)
    tickers = TICKERS
    shocks = rng.normal(0.0005, 0.012, size=(n, len(tickers)))
    prices = pd.DataFrame(100 * np.exp(np.cumsum(shocks, axis=0)), columns=tickers)
    prices.index = pd.bdate_range("2010-01-04", periods=n, name="Date")
    benchmark = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, n))), index=prices.index)
    rf = pd.Series(0.02, index=prices.index)
    return PriceData(prices=prices, benchmark=benchmark, rf_annual=rf, meta={"sha256": "synthetic"})


def test_perturbing_the_future_cannot_change_a_past_weight() -> None:
    data = synthetic_data()
    cfg = Config(
        project=ProjectConfig(seed=1),
        data=DataConfig(universe=tuple(TICKERS), min_observations=1200),
        estimation=EstimationConfig(mu="capm_spy", sigma="ledoit_wolf"),
        optimization=OptimizationConfig(max_weight=0.4, l2_lambda=0.0, slsqp_starts=3),
    )
    asof = pd.Timestamp(data.prices.index[-200])

    strategy_a = make_strategy(cfg)
    weights_a = strategy_a(asof, estimation_window(data, asof, cfg))

    corrupted = data.prices.copy()
    corrupted.loc[corrupted.index > asof] *= np.linspace(0.2, 5.0, int((corrupted.index > asof).sum()))[:, None]
    data_b = PriceData(
        prices=corrupted, benchmark=data.benchmark, rf_annual=data.rf_annual, meta=data.meta
    )

    strategy_b = make_strategy(cfg)
    weights_b = strategy_b(asof, estimation_window(data_b, asof, cfg))

    np.testing.assert_allclose(weights_a.to_numpy(), weights_b.to_numpy(), atol=1e-12)


def test_estimation_window_ends_at_the_rebalance_date() -> None:
    data = synthetic_data()
    cfg = Config(data=DataConfig(universe=tuple(TICKERS), min_observations=1200))
    asof = pd.Timestamp(data.prices.index[1400])
    window = estimation_window(data, asof, cfg)
    assert window.prices.index.max() == asof
    assert len(window.prices) == 5 * 252 + 1


def test_first_eligible_date_respects_the_estimation_window() -> None:
    data = synthetic_data()
    cfg = Config(data=DataConfig(universe=tuple(TICKERS), min_observations=1200))
    first = first_eligible_date(data, cfg)
    assert first == pd.Timestamp(data.prices.index[5 * 252])
    assert first > data.prices.index[0]
