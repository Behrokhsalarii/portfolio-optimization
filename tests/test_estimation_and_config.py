"""Estimator algebra, Black-Litterman limits, and configuration validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_opt.config import Config, DataConfig, EstimationConfig, OptimizationConfig, load_config
from portfolio_opt.estimation import (
    arithmetic_expected_returns,
    black_litterman,
    geometric_expected_returns,
    sigma_by_name,
)

TICKERS = ["A", "B", "C", "D"]


@pytest.fixture
def returns() -> pd.DataFrame:
    """Correlated panel: a common factor plus idiosyncratic noise."""
    rng = np.random.default_rng(19)
    common = rng.normal(0.0004, 0.008, size=(600, 1))
    idio = rng.normal(0.0, 0.009, size=(600, len(TICKERS)))
    frame = pd.DataFrame(common + idio, columns=TICKERS)
    frame.index = pd.bdate_range("2018-01-01", periods=600)
    return frame


def test_geometric_matches_compound_growth() -> None:
    prices = pd.DataFrame(
        {"A": [100.0, 110.0, 121.0], "B": [50.0, 50.0, 50.0]}, index=pd.bdate_range("2020-01-01", periods=3)
    )
    cagr = geometric_expected_returns(prices)
    assert cagr["A"] == pytest.approx((1.21) ** (252 / 2) - 1, rel=1e-10)
    assert cagr["B"] == pytest.approx(0.0, abs=1e-12)


def test_arithmetic_is_the_sample_mean_annualised(returns: pd.DataFrame) -> None:
    mu = arithmetic_expected_returns(returns)
    assert mu["A"] == pytest.approx(returns["A"].mean() * 252, rel=1e-12)


@pytest.mark.parametrize("method", ["sample", "ledoit_wolf", "oas"])
def test_covariances_are_symmetric_positive_definite(returns: pd.DataFrame, method: str) -> None:
    sigma = sigma_by_name(method, returns)
    matrix = sigma.to_numpy()
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
    assert np.linalg.eigvalsh(matrix).min() > 0
    assert list(sigma.index) == TICKERS
    assert list(sigma.columns) == TICKERS


def test_ledoit_wolf_is_better_conditioned_than_sample(returns: pd.DataFrame) -> None:
    sample = sigma_by_name("sample", returns)
    shrunk = sigma_by_name("ledoit_wolf", returns)
    assert np.linalg.cond(shrunk.to_numpy()) <= np.linalg.cond(sample.to_numpy())


def test_black_litterman_without_views_returns_the_prior(returns: pd.DataFrame) -> None:
    sigma = sigma_by_name("ledoit_wolf", returns)
    market = pd.Series([0.25, 0.25, 0.25, 0.25], index=TICKERS)
    mu, posterior_sigma, diagnostics = black_litterman(sigma, market, tau=0.05, views=())
    w = market.to_numpy()
    var_m = float(w @ sigma.to_numpy() @ w)
    delta = 0.30 / np.sqrt(var_m)
    expected = pd.Series(delta * sigma.to_numpy() @ w, index=TICKERS)
    pd.testing.assert_series_equal(mu, expected, check_names=False)
    assert diagnostics["n_views"] == 0
    assert np.linalg.eigvalsh(posterior_sigma.to_numpy()).min() > 0


def test_black_litterman_moves_toward_a_bullish_view(returns: pd.DataFrame) -> None:
    sigma = sigma_by_name("ledoit_wolf", returns)
    market = pd.Series([0.25, 0.25, 0.25, 0.25], index=TICKERS)
    prior, _, _ = black_litterman(sigma, market, views=())
    posterior, _, diagnostics = black_litterman(sigma, market, views=(("A", 0.20),), view_confidence=0.8)
    assert posterior["A"] > prior["A"]
    assert diagnostics["n_views"] == 1
    # A view on one asset moves the others only through the covariance.
    assert (posterior["B"] - prior["B"]) != pytest.approx(0.0)


def test_config_validation_rejects_nonsense() -> None:
    with pytest.raises(ValueError, match="benchmark"):
        DataConfig(universe=("A", "B"), benchmark="A")
    with pytest.raises(ValueError, match="duplicates"):
        DataConfig(universe=("A", "A"))
    with pytest.raises(ValueError, match="max_weight"):
        OptimizationConfig(max_weight=1.5)
    with pytest.raises(ValueError, match="min_weight"):
        OptimizationConfig(min_weight=0.5, max_weight=0.4)
    with pytest.raises(ValueError, match="l2_lambda"):
        OptimizationConfig(l2_lambda=-1.0)


def test_config_replace_merges_nested_sections(tmp_path) -> None:
    cfg = Config(estimation=EstimationConfig(mu="arithmetic", sigma="sample"))
    updated = cfg.replace(estimation={"mu": "capm_spy"}, optimization={"max_weight": 0.15})
    assert updated.estimation.mu == "capm_spy"
    assert updated.estimation.sigma == "sample"  # untouched keys survive
    assert updated.optimization.max_weight == 0.15


def test_load_config_reads_the_shipped_yaml() -> None:
    cfg = load_config("config/default.yaml", root=".")
    assert cfg.data.benchmark == "SPY"
    assert len(cfg.data.universe) == 12
    assert cfg.estimation.mu == "capm_spy"
    assert cfg.data.rf_ticker.startswith("^")
    assert cfg.backtest.cost_bps == 10.0
