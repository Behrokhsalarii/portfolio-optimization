"""F-06 regression: metric formulas, locked by hand-computed fixtures.

Every expected value below is computed in the test from the definition, not copied
from the implementation - so a change in a formula breaks the test rather than
silently changing a headline number in the report.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from portfolio_opt import metrics

TRADING_DAYS = 252


@pytest.fixture
def simple_returns() -> pd.Series:
    # 4 days, deliberately asymmetric so drawdowns and downside deviation matter.
    index = pd.bdate_range("2020-01-01", periods=4)
    return pd.Series([0.10, -0.05, 0.02, -0.20], index=index)


def test_cagr_matches_geometric_definition(simple_returns: pd.Series) -> None:
    total = np.prod(1 + simple_returns.to_numpy())
    years = len(simple_returns) / TRADING_DAYS
    expected = total ** (1 / years) - 1
    assert metrics.cagr(simple_returns) == pytest.approx(expected, rel=1e-12)


def test_arithmetic_annual_return_is_reported_separately(simple_returns: pd.Series) -> None:
    expected = simple_returns.mean() * TRADING_DAYS
    assert metrics.arithmetic_annual_return(simple_returns) == pytest.approx(expected, rel=1e-12)
    assert metrics.arithmetic_annual_return(simple_returns) != pytest.approx(metrics.cagr(simple_returns))


def test_volatility_uses_sample_std(simple_returns: pd.Series) -> None:
    expected = simple_returns.std(ddof=1) * math.sqrt(TRADING_DAYS)
    assert metrics.annual_volatility(simple_returns) == pytest.approx(expected, rel=1e-12)


def test_sharpe_against_a_risk_free_series(simple_returns: pd.Series) -> None:
    rf = pd.Series(0.0002, index=simple_returns.index)
    excess = simple_returns - rf
    expected = excess.mean() * TRADING_DAYS / (excess.std(ddof=1) * math.sqrt(TRADING_DAYS))
    assert metrics.sharpe_ratio(simple_returns, rf) == pytest.approx(expected, rel=1e-12)
    # A constant-rf shortcut must give the same answer (sanity, not a second definition).
    assert metrics.sharpe_ratio(simple_returns, 0.0002) == pytest.approx(expected, rel=1e-12)


def test_sortino_uses_downside_deviation_not_std_of_negatives(simple_returns: pd.Series) -> None:
    shortfall = np.minimum(simple_returns.to_numpy(), 0.0)
    downside = math.sqrt(np.mean(shortfall**2)) * math.sqrt(TRADING_DAYS)
    expected = simple_returns.mean() * TRADING_DAYS / downside
    assert metrics.sortino_ratio(simple_returns) == pytest.approx(expected, rel=1e-12)
    # The old (wrong) denominator is materially different.
    wrong = simple_returns[simple_returns < 0].std(ddof=1) * math.sqrt(TRADING_DAYS)
    assert abs(wrong - downside) > 1e-3


def test_max_drawdown_and_calmar(simple_returns: pd.Series) -> None:
    equity = (1 + simple_returns).cumprod()
    drawdown = equity / equity.cummax() - 1
    assert metrics.max_drawdown(simple_returns) == pytest.approx(drawdown.min(), rel=1e-12)
    expected_calmar = metrics.cagr(simple_returns) / abs(drawdown.min())
    assert metrics.calmar_ratio(simple_returns) == pytest.approx(expected_calmar, rel=1e-12)


def test_information_ratio(simple_returns: pd.Series) -> None:
    benchmark = pd.Series([0.01, -0.01, 0.01, -0.02], index=simple_returns.index)
    active = simple_returns - benchmark
    expected = active.mean() * TRADING_DAYS / (active.std(ddof=1) * math.sqrt(TRADING_DAYS))
    assert metrics.information_ratio(simple_returns, benchmark) == pytest.approx(expected, rel=1e-12)


def test_performance_summary_labels_its_protocol(simple_returns: pd.Series) -> None:
    summary = metrics.performance_summary(simple_returns, 0.0, label="fixture")
    assert summary["label"] == "fixture"
    assert summary["years"] == pytest.approx(len(simple_returns) / TRADING_DAYS)
    assert summary["final_growth"] == pytest.approx(float((1 + simple_returns).prod()))
    assert set(["cagr", "sharpe", "sortino", "max_drawdown", "calmar", "hit_rate"]).issubset(summary)


def test_rolling_sharpe_window() -> None:
    rng = np.random.default_rng(0)
    returns = pd.Series(rng.normal(0.0005, 0.01, 600), index=pd.bdate_range("2020-01-01", periods=600))
    rolling = metrics.rolling_sharpe(returns, 0.0, window=252)
    assert rolling.isna().sum() == 251
    window = returns.iloc[:252]
    expected = window.mean() * TRADING_DAYS / (window.std(ddof=1) * math.sqrt(TRADING_DAYS))
    assert rolling.iloc[251] == pytest.approx(expected, rel=1e-10)
