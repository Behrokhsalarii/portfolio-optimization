"""R8/F-07 regression: VaR must be formula-checked *and* exception-counted.

The audited notebook printed a historical VaR with a negative sign, promised a
parametric VaR it never implemented, and never counted a single breach. The Kupiec
test below is the difference between a drawing and risk analytics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from portfolio_opt.risk import (
    ewma_volatility,
    exception_backtest,
    historical_cvar,
    historical_var,
    kupiec_pof,
    parametric_cvar,
    parametric_var,
    rolling_var,
)


def fixture_returns() -> pd.Series:
    index = pd.bdate_range("2020-01-01", periods=300)
    return pd.Series(np.linspace(-0.03, 0.03, 300), index=index)


def test_historical_var_is_a_positive_loss() -> None:
    returns = fixture_returns()
    expected = -np.quantile(returns.to_numpy(), 0.05)
    assert historical_var(returns, 0.95) == pytest.approx(expected, rel=1e-12)
    assert historical_var(returns, 0.95) > 0


def test_parametric_var_matches_the_gaussian_formula() -> None:
    rng = np.random.default_rng(2)
    returns = pd.Series(rng.normal(0.0004, 0.011, 5000))
    z = stats.norm.ppf(0.05)
    expected = -(returns.mean() + z * returns.std(ddof=1))
    assert parametric_var(returns, 0.95) == pytest.approx(expected, rel=1e-12)
    expected_cvar = returns.std(ddof=1) * stats.norm.pdf(z) / 0.05 - returns.mean()
    assert parametric_cvar(returns, 0.95) == pytest.approx(expected_cvar, rel=1e-12)
    assert historical_cvar(returns, 0.95) > 0


def test_cvar_is_at_least_var() -> None:
    rng = np.random.default_rng(3)
    returns = pd.Series(rng.standard_t(4, 2000) * 0.01)
    for alpha in (0.95, 0.99):
        assert historical_cvar(returns, alpha) >= historical_var(returns, alpha) - 1e-12
        assert parametric_cvar(returns, alpha) >= parametric_var(returns, alpha) - 1e-12


def test_rolling_var_uses_only_past_data() -> None:
    returns = fixture_returns()
    var = rolling_var(returns, alpha=0.95, window=50, method="historical")
    # No forecast can exist before the first full window, and none may use today's return.
    assert var.iloc[:50].isna().all()
    perturbed = returns.copy()
    perturbed.iloc[200:] *= 3.0
    var_perturbed = rolling_var(perturbed, alpha=0.95, window=50, method="historical")
    pd.testing.assert_series_equal(var.iloc[:200], var_perturbed.iloc[:200])


def test_exception_counting_and_kupiec() -> None:
    rng = np.random.default_rng(6)
    returns = pd.Series(rng.normal(0, 0.01, 2000), index=pd.bdate_range("2015-01-01", periods=2000))
    # 95% one-day Gaussian VaR for sigma = 1%: z_{0.05} * sigma = 1.645%.
    var = pd.Series(0.01645, index=returns.index)
    payload = exception_backtest(returns, var, alpha=0.95, notional=1_000_000)
    assert payload["n_obs"] == 2000
    assert payload["exceedances"] == int((returns < -var).sum())
    assert 0.03 < payload["observed_rate"] < 0.07
    assert payload["mean_excess_loss_dollars"] > 0
    assert "p_value" in payload


def test_kupiec_rejects_a_clearly_wrong_model() -> None:
    # 20 breaches out of 100 at 95% is far too many: the test must reject.
    payload = kupiec_pof(20, 100, 0.95)
    assert payload["p_value"] < 0.01
    assert "reject" in payload["verdict"]
    # A model with the right frequency must not be rejected.
    assert kupiec_pof(5, 100, 0.95)["p_value"] > 0.05


def test_ewma_volatility_is_shifted_and_positive() -> None:
    rng = np.random.default_rng(8)
    returns = pd.Series(rng.normal(0, 0.01, 400))
    vol = ewma_volatility(returns, halflife=30)
    assert (vol > 0).all()
    assert vol.notna().all()
    # A volatility spike must show up in the *following* observations, not the same one.
    shocked = returns.copy()
    shocked.iloc[200] = -0.20
    vol_shocked = ewma_volatility(shocked, halflife=30)
    assert vol_shocked.iloc[201] > vol.iloc[201]
    assert vol_shocked.iloc[200] == pytest.approx(vol.iloc[200], rel=1e-12)
