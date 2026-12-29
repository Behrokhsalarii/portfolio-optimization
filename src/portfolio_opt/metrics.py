"""Performance metrics with the formulas written down next to the code.

Every definition here differs from the audited notebook in a way that changes a
headline number, so each one is stated explicitly and locked by a hand-computed
fixture in ``tests/test_metrics_fixtures.py``:

===================  ==========================================  ======================================
metric               formula here                                 what the notebook did
===================  ==========================================  ======================================
annual return        geometric CAGR from the equity curve         ``mean(r) * 252`` (arithmetic)
volatility           ``std(r, ddof=1) * sqrt(252)``                same, but no ddof convention
Sharpe               ``mean(r - rf_d) * 252 / (std(r - rf_d) * sqrt(252))``   constant 2% rf for a decade
Sortino              ``(mean(r) - MAR) * 252 / downside_dev * sqrt(252)``    ``std`` of negative returns only
Calmar               ``CAGR / |max drawdown|``                     arithmetic return / |DD|
drawdown             ``equity / cummax(equity) - 1``               same (mechanically correct)
information ratio    ``mean(r - r_b) * 252 / (std(r - r_b) * sqrt(252))``  not defined
===================  ==========================================  ======================================

The risk-free rate is a *series* (13-week T-bill). A constant rate is available
only as an explicit sensitivity case (E7), never as the default.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import TRADING_DAYS


def equity_curve(returns: pd.Series, initial: float = 1.0) -> pd.Series:
    """Compound simple returns into an equity path (geometric, not additive)."""
    return initial * (1.0 + returns.fillna(0.0)).cumprod()


def cagr(returns: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    """Geometric annual growth rate of the compounded return series."""
    returns = returns.dropna()
    if returns.empty:
        return float("nan")
    total = float((1.0 + returns).prod())
    if total <= 0:
        return -1.0
    years = len(returns) / trading_days
    return float(total ** (1.0 / years) - 1.0)


def arithmetic_annual_return(returns: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    """Reported only in estimator tables, always labelled as arithmetic."""
    return float(returns.dropna().mean() * trading_days)


def annual_volatility(returns: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    """Sample standard deviation of daily returns, annualised by ``sqrt(252)``."""
    return float(returns.dropna().std(ddof=1) * np.sqrt(trading_days))


def annualised_excess(returns: pd.Series, rf_daily: pd.Series | float) -> pd.Series:
    """Daily return in excess of the risk-free series (aligned, no filling)."""
    if isinstance(rf_daily, pd.Series):
        rf = rf_daily.reindex(returns.index)
        if rf.isna().any():
            raise ValueError("risk-free series does not cover the return index")
        return returns - rf
    return returns - float(rf_daily)


def sharpe_ratio(
    returns: pd.Series,
    rf_daily: pd.Series | float = 0.0,
    trading_days: int = TRADING_DAYS,
) -> float:
    """Annualised Sharpe ratio computed on excess returns."""
    excess = annualised_excess(returns.dropna(), rf_daily)
    sd = float(excess.std(ddof=1))
    if sd == 0 or np.isnan(sd):
        return float("nan")
    return float(excess.mean() * trading_days / (sd * np.sqrt(trading_days)))


def downside_deviation(
    returns: pd.Series,
    mar_daily: float = 0.0,
    trading_days: int = TRADING_DAYS,
) -> float:
    """Annualised downside deviation against a minimum acceptable return.

    ``sqrt(mean(min(r - MAR, 0)^2)) * sqrt(252)`` - the denominator of Sortino.
    Note the difference from ``std(returns < 0)``: the mean of the truncated
    sample is *not* removed, and upside observations are not discarded.
    """
    shortfall = np.minimum(returns.dropna() - mar_daily, 0.0)
    return float(np.sqrt(np.mean(np.square(shortfall))) * np.sqrt(trading_days))


def sortino_ratio(
    returns: pd.Series,
    rf_daily: pd.Series | float = 0.0,
    trading_days: int = TRADING_DAYS,
) -> float:
    """``(annualised excess return) / downside deviation`` with MAR = risk-free."""
    excess = annualised_excess(returns.dropna(), rf_daily)
    # Working in excess space puts the MAR at zero, so the numerator and the
    # downside deviation use the same target and the ratio is scale-consistent.
    dd = downside_deviation(excess, 0.0, trading_days)
    if dd == 0:
        return float("nan")
    return float(excess.mean() * trading_days / dd)


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Fractional drawdown from the running peak of the equity curve (<= 0)."""
    equity = equity_curve(returns)
    return equity / equity.cummax() - 1.0


def max_drawdown(returns: pd.Series) -> float:
    """Most negative peak-to-trough drawdown (a negative number)."""
    dd = drawdown_series(returns)
    return float(dd.min()) if not dd.empty else float("nan")


def calmar_ratio(returns: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    """``CAGR / |max drawdown|`` - annual return is geometric, drawdown is full-window."""
    mdd = abs(max_drawdown(returns))
    if mdd == 0:
        return float("nan")
    return float(cagr(returns, trading_days) / mdd)


def information_ratio(returns: pd.Series, benchmark_returns: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    """Active return per unit of tracking error, both annualised."""
    active = returns.dropna() - benchmark_returns.reindex(returns.dropna().index)
    te = float(active.std(ddof=1))
    if te == 0 or np.isnan(te):
        return float("nan")
    return float(active.mean() * trading_days / (te * np.sqrt(trading_days)))


def turnover_annualised(traded_notional: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    """Sum of one-way traded notional per year (as a fraction of portfolio value)."""
    if traded_notional.empty:
        return 0.0
    per_year = float(traded_notional.sum()) / (len(traded_notional) / trading_days)
    return per_year


def rolling_sharpe(
    returns: pd.Series,
    rf_daily: pd.Series | float = 0.0,
    window: int = TRADING_DAYS,
    trading_days: int = TRADING_DAYS,
) -> pd.Series:
    """Rolling annualised Sharpe, used to show *when* a strategy earned its ratio."""
    excess = annualised_excess(returns.dropna(), rf_daily)
    mean = excess.rolling(window).mean() * trading_days
    sd = excess.rolling(window).std(ddof=1) * np.sqrt(trading_days)
    return (mean / sd).rename(f"rolling_sharpe_{window}d")


def hit_rate(returns: pd.Series) -> float:
    """Share of positive days."""
    r = returns.dropna()
    return float((r > 0).mean()) if len(r) else float("nan")


def performance_summary(
    returns: pd.Series,
    rf_daily: pd.Series | float = 0.0,
    benchmark_returns: pd.Series | None = None,
    trading_days: int = TRADING_DAYS,
    label: str = "portfolio",
) -> dict[str, float]:
    """One row of the walk-forward table, with every convention made explicit."""
    returns = returns.dropna()
    out = {
        "label": label,  # type: ignore[dict-item]
        "start": returns.index.min().date().isoformat() if len(returns) else "",
        "end": returns.index.max().date().isoformat() if len(returns) else "",
        "years": len(returns) / trading_days,
        "cagr": cagr(returns, trading_days),
        "arithmetic_annual_return": arithmetic_annual_return(returns, trading_days),
        "annual_volatility": annual_volatility(returns, trading_days),
        "sharpe": sharpe_ratio(returns, rf_daily, trading_days),
        "sortino": sortino_ratio(returns, rf_daily, trading_days),
        "max_drawdown": max_drawdown(returns),
        "calmar": calmar_ratio(returns, trading_days),
        "hit_rate": hit_rate(returns),
        "final_growth": float(equity_curve(returns).iloc[-1]) if len(returns) else float("nan"),
    }
    if benchmark_returns is not None:
        out["information_ratio"] = information_ratio(returns, benchmark_returns, trading_days)
        out["benchmark_cagr"] = cagr(benchmark_returns, trading_days)
        out["excess_cagr_vs_benchmark"] = out["cagr"] - out["benchmark_cagr"]
    return out
