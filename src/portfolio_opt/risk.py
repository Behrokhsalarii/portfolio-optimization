"""Value-at-risk and expected shortfall, with the exception backtest that makes them risk analytics.

The audited notebook printed a historical VaR on in-sample optimised weights,
labelled the loss negative, promised a parametric Gaussian VaR it never
implemented, and never counted a single exceedance. A VaR that is not
exception-counted is a drawing.

Everything here is a **1-day** horizon, reported as a **positive loss in currency**
on a stated notional, and evaluated out-of-sample with a rolling window:

* historical VaR: the empirical ``(1-alpha)`` quantile of past daily returns;
* parametric VaR: ``VaR = -(mu + z_{1-alpha} * sigma)`` with ``z`` the standard
  normal quantile (the formula, written out, because the notebook only claimed it);
* EWMA-scaled VaR: same formula with a RiskMetrics exponentially weighted
  volatility forecast, computed only from data available *before* the day it is
  applied to;
* CVaR (expected shortfall): the mean loss beyond the VaR threshold;
* Kupiec proportion-of-failures test on the out-of-sample exceedance count.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .utils import TRADING_DAYS


def historical_var(returns: pd.Series, alpha: float = 0.95) -> float:
    """Historical VaR as a positive *return loss* (e.g. 0.021 = 2.1% of value)."""
    clean = returns.dropna()
    if clean.empty:
        return float("nan")
    return float(-np.quantile(clean.to_numpy(), 1.0 - alpha))


def historical_cvar(returns: pd.Series, alpha: float = 0.95) -> float:
    """Mean loss in the tail beyond the historical VaR (positive return loss)."""
    clean = returns.dropna()
    if clean.empty:
        return float("nan")
    threshold = np.quantile(clean.to_numpy(), 1.0 - alpha)
    tail = clean[clean <= threshold]
    return float(-tail.mean()) if len(tail) else float("nan")


def parametric_var(returns: pd.Series, alpha: float = 0.95) -> float:
    """Gaussian VaR: ``-(mu + z_{1-alpha} sigma)`` with ``mu``, ``sigma`` daily."""
    clean = returns.dropna()
    if clean.empty:
        return float("nan")
    mu = float(clean.mean())
    sigma = float(clean.std(ddof=1))
    z = float(stats.norm.ppf(1.0 - alpha))
    return float(-(mu + z * sigma))


def parametric_cvar(returns: pd.Series, alpha: float = 0.95) -> float:
    """Gaussian expected shortfall: ``sigma * phi(z) / (1-alpha) - mu``."""
    clean = returns.dropna()
    if clean.empty:
        return float("nan")
    mu = float(clean.mean())
    sigma = float(clean.std(ddof=1))
    z = float(stats.norm.ppf(1.0 - alpha))
    return float(sigma * stats.norm.pdf(z) / (1.0 - alpha) - mu)


def ewma_volatility(returns: pd.Series, halflife: int = 63) -> pd.Series:
    """RiskMetrics EWMA volatility, shifted by one day so it is a *forecast*.

    ``sigma_t^2 = lambda sigma_{t-1}^2 + (1-lambda) r_{t-1}^2`` with
    ``lambda = exp(-ln2 / halflife)``. The one-day shift is what keeps the
    exception backtest honest.
    """
    r = returns.dropna()
    lam = float(np.exp(-np.log(2.0) / halflife))
    variance = np.empty(len(r))
    variance[0] = float(r.iloc[:max(20, len(r) // 20)].var(ddof=1))
    arr = r.to_numpy(dtype=float)
    for i in range(1, len(r)):
        variance[i] = lam * variance[i - 1] + (1.0 - lam) * arr[i - 1] ** 2
    return pd.Series(np.sqrt(variance), index=r.index, name=f"ewma_vol_{halflife}")


def rolling_var(
    returns: pd.Series,
    alpha: float = 0.95,
    window: int = 252,
    method: str = "historical",
    halflife: int = 63,
) -> pd.Series:
    """One-day VaR (positive loss) forecast for each day from *prior* data only.

    ``method`` is ``historical``, ``parametric`` or ``ewma_parametric``. The return
    at date ``t`` is never used to build the threshold applied to date ``t``.
    """
    r = returns.dropna()
    if method == "historical":
        var = r.rolling(window).apply(lambda x: -np.quantile(x, 1.0 - alpha), raw=True)
    elif method == "parametric":
        z = float(stats.norm.ppf(1.0 - alpha))
        mu = r.rolling(window).mean()
        sigma = r.rolling(window).std(ddof=1)
        var = -(mu + z * sigma)
    elif method == "ewma_parametric":
        z = float(stats.norm.ppf(1.0 - alpha))
        sigma = ewma_volatility(r, halflife)
        var = -(z * sigma)
    else:  # pragma: no cover - guarded by callers
        raise ValueError(f"unknown VaR method: {method}")
    return var.shift(1).rename(f"var_{method}_{int(alpha * 100)}")


def kupiec_pof(exceedances: int, n_obs: int, alpha: float = 0.95) -> dict:
    """Kupiec proportion-of-failures test (unconditional coverage)."""
    if n_obs == 0:
        return {"lr": float("nan"), "p_value": float("nan"), "verdict": "no observations"}
    p = 1.0 - alpha
    x = exceedances
    if x == 0:
        lr = -2.0 * (n_obs * np.log(1.0 - p))
    elif x == n_obs:
        lr = -2.0 * (n_obs * np.log(p))
    else:
        pi_hat = x / n_obs
        log_null = (n_obs - x) * np.log(1.0 - p) + x * np.log(p)
        log_alt = (n_obs - x) * np.log(1.0 - pi_hat) + x * np.log(pi_hat)
        lr = -2.0 * (log_null - log_alt)
    p_value = float(stats.chi2.sf(max(lr, 0.0), df=1))
    return {
        "lr": float(max(lr, 0.0)),
        "p_value": p_value,
        "verdict": "fail to reject" if p_value > 0.05 else "reject (coverage wrong)",
    }


def exception_backtest(
    returns: pd.Series,
    var_series: pd.Series,
    alpha: float = 0.95,
    notional: float = 1_000_000.0,
) -> dict:
    """Count out-of-sample breaches of a rolling VaR and test their frequency.

    Returns observed vs expected exceedance rates, the Kupiec statistics, and the
    mean loss *conditional* on a breach (the number that tells a risk manager how
    wrong the model is when it is wrong).
    """
    frame = pd.DataFrame({"r": returns, "var": var_series}).dropna()
    if frame.empty:
        return {"method": "empty", "n_obs": 0}
    breaches = frame["r"] < -frame["var"]
    n_obs = len(frame)
    x = int(breaches.sum())
    excess_loss = (-frame.loc[breaches, "r"] - frame.loc[breaches, "var"])
    payload = {
        "n_obs": n_obs,
        "exceedances": x,
        "observed_rate": x / n_obs,
        "expected_rate": 1.0 - alpha,
        "mean_var_pct": float(frame["var"].mean()),
        "mean_var_dollars": float(frame["var"].mean() * notional),
        "mean_excess_loss_pct": float(excess_loss.mean()) if len(excess_loss) else 0.0,
        "mean_excess_loss_dollars": float(excess_loss.mean() * notional) if len(excess_loss) else 0.0,
    }
    payload.update(kupiec_pof(x, n_obs, alpha))
    return payload


def risk_report(
    returns: pd.Series,
    alpha_grid: tuple[float, ...] = (0.95, 0.99),
    notional: float = 1_000_000.0,
    window: int = 252,
    halflife: int = 63,
) -> dict:
    """Full VaR horse race on one out-of-sample return stream (experiment E9)."""
    out: dict[str, dict] = {}
    for alpha in alpha_grid:
        row: dict[str, object] = {
            "in_sample_historical_var_pct": historical_var(returns, alpha),
            "in_sample_parametric_var_pct": parametric_var(returns, alpha),
            "in_sample_historical_cvar_pct": historical_cvar(returns, alpha),
            "in_sample_parametric_cvar_pct": parametric_cvar(returns, alpha),
        }
        for method in ("historical", "parametric", "ewma_parametric"):
            var = rolling_var(returns, alpha=alpha, window=window, method=method, halflife=halflife)
            payload = exception_backtest(returns, var, alpha=alpha, notional=notional)
            for key, value in payload.items():
                row[f"{method}_{key}"] = value
        var_dollars = {
            "historical": row["in_sample_historical_var_pct"],
            "parametric": row["in_sample_parametric_var_pct"],
        }
        for key, value in var_dollars.items():
            row[f"{key}_var_dollars"] = float(value) * notional  # type: ignore[arg-type]
        row["notional"] = notional
        row["horizon_days"] = 1
        out[f"{int(alpha * 100)}"] = row
    return out


def tail_ratio(returns: pd.Series) -> float:
    """Ratio of the 95th to the 5th percentile of returns (tail asymmetry)."""
    r = returns.dropna()
    if r.empty:
        return float("nan")
    up = np.quantile(r.to_numpy(), 0.95)
    down = abs(np.quantile(r.to_numpy(), 0.05))
    return float(up / down) if down > 0 else float("nan")


def rolling_regime_stats(returns: pd.Series, window: int = TRADING_DAYS) -> pd.DataFrame:
    """Rolling annualised return, volatility and correlation-ready moments (EDA)."""
    frame = pd.DataFrame(
        {
            "rolling_mean": returns.rolling(window).mean() * TRADING_DAYS,
            "rolling_vol": returns.rolling(window).std(ddof=1) * np.sqrt(TRADING_DAYS),
            "drawdown": returns.add(1).cumprod().div(returns.add(1).cumprod().cummax()).sub(1.0),
        }
    )
    return frame
