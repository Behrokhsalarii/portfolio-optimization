"""Expected-return and covariance estimators, plus the negative control that matters.

The audited notebook ran two "cross-validated" branches that were in fact two
different estimation problems: a hand-rolled SLSQP branch on *sample* means and
covariance, and a PyPortfolioOpt branch on *CAPM* means and a Ledoit-Wolf
covariance. It also called ``capm_return(prices)`` **without a market series**, in
which case PyPortfolioOpt silently substitutes the equally-weighted portfolio of
the very same assets as the "market". That makes the CAPM means algebraically
proportional to ``Sigma @ 1``, and the maximum-Sharpe portfolio equal-weighted by
construction - an artefact of the library default, not a finding about markets.

This module makes the distinction explicit and testable:

``capm_expected_returns``
    CAPM with an **explicit** market series (the benchmark). Requires the market
    argument; there is no code path that guesses one.
``capm_expected_returns_equal_weight_proxy``
    The library default, kept **only** as a documented negative control, together
    with :func:`ew_proxy_identity_ratio` which prints the proportionality constant.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.covariance import OAS, LedoitWolf

from .config import Config
from .data import PriceData
from .utils import TRADING_DAYS, get_logger

logger = get_logger("estimation")

MuMethod = Literal[
    "arithmetic",
    "geometric",
    "capm_spy",
    "capm_ew_proxy",
    "black_litterman",
]
SigmaMethod = Literal["sample", "ledoit_wolf", "oas"]


@dataclass(frozen=True)
class Estimate:
    """A frozen pair of estimators plus the diagnostics a reviewer will ask for."""

    mu: pd.Series
    sigma: pd.DataFrame
    diagnostics: dict = field(default_factory=dict)

    def validate(self, universe: list[str]) -> None:
        if list(self.mu.index) != list(universe):
            raise ValueError("mu index does not match canonical universe order")
        if list(self.sigma.index) != list(universe) or list(self.sigma.columns) != list(universe):
            raise ValueError("sigma labels do not match canonical universe order")
        eig_min = float(np.linalg.eigvalsh(self.sigma.to_numpy()).min())
        if eig_min <= 0:
            raise ValueError(f"covariance matrix is not positive definite (min eig {eig_min:.3e})")


# ---------------------------------------------------------------------------
# Expected returns
# ---------------------------------------------------------------------------
def arithmetic_expected_returns(returns: pd.DataFrame) -> pd.Series:
    """``mean(r) * 252`` - noisy, upward-biased for compounding, but the textbook input."""
    return returns.mean() * TRADING_DAYS


def geometric_expected_returns(prices: pd.DataFrame) -> pd.Series:
    """Per-asset CAGR implied by the window: ``(P_end/P_start)^(252/n) - 1``."""
    n = len(prices)
    if n < 2:
        raise ValueError("need at least two prices to compute a CAGR")
    growth = (prices.iloc[-1] / prices.iloc[0]).astype(float)
    return growth ** (TRADING_DAYS / (n - 1)) - 1.0


def capm_expected_returns(
    returns: pd.DataFrame,
    market_returns: pd.Series,
    rf_annual: float,
    market_risk_premium: Literal["arithmetic", "geometric"] = "arithmetic",
) -> tuple[pd.Series, dict]:
    """CAPM with an **explicit** market.

    ``E[r_i] = rf + beta_i * (E[r_m] - rf)`` with
    ``beta_i = Cov(r_i - rf_d, r_m - rf_d) / Var(r_m - rf_d)`` estimated on daily
    returns over the same window, and ``E[r_m]`` = annualised market mean
    (arithmetic by default). The market argument is required - there is no
    "guess the market" default, because that default is the bug.
    """
    if market_returns is None:
        raise ValueError(
            "capm_expected_returns requires an explicit market series. "
            "If you want the equally-weighted-proxy behaviour, call "
            "capm_expected_returns_equal_weight_proxy and label it a negative control."
        )
    if not market_returns.index.equals(returns.index):
        raise ValueError("market and asset returns must share the trading-day index")

    rf_daily = rf_annual / TRADING_DAYS
    excess_assets = returns - rf_daily
    excess_market = market_returns - rf_daily
    var_m = float(excess_market.var(ddof=1))
    if var_m <= 0:
        raise ValueError("degenerate market variance")
    betas = excess_assets.apply(lambda col: float(col.cov(excess_market, ddof=1) / var_m))

    if market_risk_premium == "arithmetic":
        market_mu = float(excess_market.mean() * TRADING_DAYS + rf_annual)
    elif market_risk_premium == "geometric":
        growth = float((1.0 + market_returns).prod())
        market_mu = growth ** (TRADING_DAYS / len(market_returns)) - 1.0
    else:  # pragma: no cover - guarded by Literal
        raise ValueError(f"unknown market_risk_premium: {market_risk_premium}")

    mu = rf_annual + betas * (market_mu - rf_annual)
    diagnostics = {
        "market_mu": market_mu,
        "market_var_daily": var_m,
        "rf_annual": rf_annual,
        "betas": betas.to_dict(),
        "ols_intercepts_annualised": (excess_assets.mean() * TRADING_DAYS - betas * excess_market.mean() * TRADING_DAYS).to_dict(),
    }
    return mu, diagnostics


def capm_expected_returns_equal_weight_proxy(
    returns: pd.DataFrame, rf_annual: float
) -> tuple[pd.Series, dict]:
    """NEGATIVE CONTROL: the PyPortfolioOpt default when no market is supplied.

    The "market" is proxied by the equally-weighted portfolio *of the same assets*.
    With ``r_m = mean_i(r_i)`` one gets ``Cov(r_i, r_m) = (Sigma @ 1)_i / n`` and
    ``Var(r_m) = (1' Sigma 1) / n^2``, so

        beta_i  ∝  (Sigma @ 1)_i          and        mu_i - rf  ∝  (Sigma @ 1)_i

    which means the mean-variance direction ``Sigma^{-1}(mu - rf)`` is proportional
    to ``Sigma^{-1} Sigma 1 = 1``: the maximum-Sharpe portfolio is **exactly**
    long-only equal weight, for any data set. This function exists so the trap can
    be reproduced, measured and shown to a reviewer - never to be shipped.
    """
    market_returns = returns.mean(axis=1)
    mu, diagnostics = capm_expected_returns(returns, market_returns, rf_annual)
    identity = ew_proxy_identity_ratio(mu, returns.cov() * TRADING_DAYS, rf_annual)
    diagnostics["ew_proxy_identity"] = identity
    diagnostics["label"] = "NEGATIVE CONTROL - equally-weighted market proxy"
    return mu, diagnostics


def ew_proxy_identity_ratio(mu: pd.Series, sigma: pd.DataFrame, rf_annual: float) -> dict:
    """Check whether ``(mu - rf)`` is proportional to ``Sigma @ 1``.

    Returns the per-asset ratio and its coefficient of variation. Under the
    equal-weight-proxy CAPM the ratio is constant to numerical precision (the audit
    measured 0.52 for all 12 assets), which is the algebraic proof that the
    resulting tangency portfolio is equal weight.
    """
    sigma_one = sigma.to_numpy() @ np.ones(sigma.shape[0])
    excess = (mu - rf_annual).to_numpy()
    ratios = excess / sigma_one
    cv = float(np.std(ratios) / abs(np.mean(ratios))) if np.mean(ratios) != 0 else float("inf")
    return {
        "ratios": dict(zip(mu.index, ratios.tolist(), strict=True)),
        "mean_ratio": float(np.mean(ratios)),
        "cv": cv,
        "is_proportional": bool(cv < 1e-6),
    }


def equal_weight_expected_returns(returns: pd.DataFrame, sigma: pd.DataFrame) -> pd.Series:
    """Cross-sectional mean of the arithmetic means - the ``1/N`` plug-in estimator.

    ``1/N`` is a *weight rule*, not an optimiser; it enters the horse race as a
    weight vector. This entry point exists only so the app can display the implied
    expected return of an equal-weighted book on the same y-axis as the optimiser.
    """
    return pd.Series(float(returns.mean().mean() * TRADING_DAYS), index=sigma.index)


# ---------------------------------------------------------------------------
# Covariance
# ---------------------------------------------------------------------------
def sigma_sample(returns: pd.DataFrame) -> pd.DataFrame:
    return returns.cov() * TRADING_DAYS


def sigma_ledoit_wolf(returns: pd.DataFrame) -> pd.DataFrame:
    """Ledoit-Wolf shrunk covariance, annualised.

    Shrinkage is not decoration: with 12 assets and ~1,200 daily observations the
    sample covariance is well-conditioned, but its *inverse* is what the optimiser
    uses, and that inverse amplifies estimation noise. E1 measures the effect on
    weights rather than asserting it.
    """
    lw = LedoitWolf(store_precision=False, assume_centered=False).fit(returns.to_numpy())
    return _to_frame(lw.covariance_, returns.columns) * TRADING_DAYS


def sigma_oas(returns: pd.DataFrame) -> pd.DataFrame:
    oas = OAS(store_precision=False, assume_centered=False).fit(returns.to_numpy())
    return _to_frame(oas.covariance_, returns.columns) * TRADING_DAYS


def _to_frame(matrix: np.ndarray, labels) -> pd.DataFrame:
    return pd.DataFrame(matrix, index=list(labels), columns=list(labels))


def sigma_by_name(name: SigmaMethod, returns: pd.DataFrame) -> pd.DataFrame:
    if name == "sample":
        return sigma_sample(returns)
    if name == "ledoit_wolf":
        return sigma_ledoit_wolf(returns)
    if name == "oas":
        return sigma_oas(returns)
    raise ValueError(f"unknown sigma estimator: {name}")


# ---------------------------------------------------------------------------
# Black-Litterman (optional, config-driven)
# ---------------------------------------------------------------------------
def black_litterman(
    sigma: pd.DataFrame,
    market_weights: pd.Series,
    tau: float = 0.05,
    views: tuple[tuple[str, float], ...] = (),
    view_confidence: float = 0.5,
) -> tuple[pd.Series, pd.DataFrame, dict]:
    """Black-Litterman posterior expected returns.

    Equilibrium prior (reverse optimisation) ``pi = delta * Sigma @ w_mkt`` with
    ``delta`` set from the market portfolio's own Sharpe ratio. Views are absolute
    (``P = I`` rows for the named assets) with ``Omega = diag(tau * P Sigma P')``
    scaled by ``(1-confidence)/confidence``. With zero views the posterior equals
    the prior, which is asserted in the test suite - that is the property that
    proves the implementation is not "a number generator with a famous name".
    """
    labels = list(sigma.index)
    if list(market_weights.index) != labels:
        raise ValueError("market weights must follow the canonical universe order")
    w = market_weights.to_numpy(dtype=float)
    if abs(w.sum() - 1.0) > 1e-9:
        raise ValueError("market weights must sum to one")

    s = sigma.to_numpy()
    # delta: market Sharpe / market variance convention => delta = SR_mkt / sigma_mkt
    var_m = float(w @ s @ w)
    sigma_m = float(np.sqrt(var_m))
    delta = 0.30 / sigma_m  # assume a 0.30 market Sharpe, as in the standard example
    pi = delta * (s @ w)

    if not views:
        posterior = pi
        posterior_sigma = sigma * (1.0 + tau)
        return (
            pd.Series(posterior, index=labels),
            posterior_sigma,
            {"delta": delta, "prior": dict(zip(labels, pi.tolist(), strict=True)), "n_views": 0},
        )

    positions = {ticker: i for i, ticker in enumerate(labels)}
    k = len(views)
    p = np.zeros((k, len(labels)))
    q = np.zeros(k)
    for row, (ticker, value) in enumerate(views):
        if ticker not in positions:
            raise ValueError(f"view on unknown asset {ticker}")
        p[row, positions[ticker]] = 1.0
        q[row] = value

    tau_sigma = tau * s
    omega = np.diag(np.diag(p @ tau_sigma @ p.T)) * ((1.0 - view_confidence) / view_confidence)
    middle = np.linalg.inv(p @ tau_sigma @ p.T + omega)
    posterior = pi + tau_sigma @ p.T @ middle @ (q - p @ pi)
    posterior_sigma = sigma + tau_sigma - tau_sigma @ p.T @ middle @ p @ tau_sigma

    return (
        pd.Series(posterior, index=labels),
        _to_frame(posterior_sigma, labels),
        {
            "delta": delta,
            "prior": dict(zip(labels, pi.tolist(), strict=True)),
            "n_views": k,
            "views": [{"asset": t, "return": float(v)} for t, v in views],
            "omega_diagonal": np.diag(omega).tolist(),
        },
    )


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def estimate_mu(
    method: MuMethod,
    window: PriceData | pd.DataFrame,
    sigma: pd.DataFrame,
    rf_annual: float,
    market_returns: pd.Series | None = None,
) -> tuple[pd.Series, dict]:
    """Dispatch a named ``mu`` estimator on an estimation window."""
    if isinstance(window, PriceData):
        returns = window.returns
        prices = window.prices
        market = window.benchmark_returns
    else:  # pragma: no cover - convenience path used by the app
        returns = window
        prices = (1.0 + returns).cumprod()
        market = None

    if method == "arithmetic":
        return arithmetic_expected_returns(returns), {"method": "arithmetic"}
    if method == "geometric":
        return geometric_expected_returns(prices), {"method": "geometric"}
    if method == "capm_spy":
        market = market if market is not None else market_returns
        mu, diag = capm_expected_returns(returns, market, rf_annual)
        diag["method"] = "capm_explicit_market"
        return mu, diag
    if method == "capm_ew_proxy":
        mu, diag = capm_expected_returns_equal_weight_proxy(returns, rf_annual)
        diag["method"] = "capm_equal_weight_proxy"
        return mu, diag
    if method == "equal_weight":
        return equal_weight_expected_returns(returns, sigma), {"method": "equal_weight_plugin"}
    if method == "black_litterman":
        raise ValueError("black_litterman requires the data window; use estimate() with cfg.estimation.mu")
    raise ValueError(f"unknown mu estimator: {method}")


def estimate(
    cfg: Config,
    window: PriceData,
    mu_method: str | None = None,
    sigma_method: str | None = None,
) -> Estimate:
    """Estimate ``(mu, Sigma)`` on one window using the configured (or overridden) methods."""
    mu_method = mu_method or cfg.estimation.mu
    sigma_method = sigma_method or cfg.estimation.sigma
    returns = window.returns
    rf_annual = float(window.rf_annual.mean())

    sigma = sigma_by_name(sigma_method, returns)  # type: ignore[arg-type]
    if mu_method == "black_litterman":
        n = sigma.shape[0]
        market_weights = pd.Series(np.full(n, 1.0 / n), index=sigma.index)  # 1/N equilibrium proxy
        mu, sigma, mu_diag = black_litterman(
            sigma,
            market_weights,
            tau=cfg.estimation.bl_tau,
            views=cfg.estimation.bl_views,
            view_confidence=cfg.estimation.bl_view_confidence,
        )
        mu_diag["method"] = "black_litterman"
        mu_diag["market_weights"] = "equal_weight_proxy (no float-adjusted cap weights in snapshot)"
    else:
        mu, mu_diag = estimate_mu(mu_method, window, sigma, rf_annual)  # type: ignore[arg-type]

    diagnostics = {
        "mu_method": mu_method,
        "sigma_method": sigma_method,
        "rf_annual_used": rf_annual,
        "window": [window.prices.index.min().date().isoformat(), window.prices.index.max().date().isoformat()],
        "n_observations": len(returns),
        "condition_number": float(np.linalg.cond(sigma.to_numpy())),
        "mu_diagnostics": mu_diag,
        "mu_annualised": mu.to_dict(),
        "sigma_vol_annualised": dict(zip(sigma.index, np.sqrt(np.diag(sigma.to_numpy())).tolist(), strict=True)),
    }
    if mu_method == "capm_ew_proxy":
        diagnostics["ew_proxy_identity"] = ew_proxy_identity_ratio(mu, sigma, rf_annual)

    est = Estimate(mu=mu, sigma=sigma, diagnostics=diagnostics)
    est.validate(window.universe)
    return est
