"""Experiments E1-E10: every table in the report is generated here, from real data.

Naming discipline matters as much as the code. Two comparisons that the original
project conflated are kept strictly apart:

``solver cross-validation`` (E3)
    *Same* mu, *same* Sigma, *same* constraints, three independent solvers. A
    disagreement here is a bug. Tolerance: L1 < 1e-3.
``estimator comparison`` (E1, E2)
    *Different* inputs. A disagreement here is the point - it measures how much of
    the "optimal" portfolio is really a choice of estimator. It is never called
    validation and it never appears as evidence that the solver works.

Each function returns tidy frames that are written verbatim to ``reports/*.csv``;
the report builder only formats them, so no number in the PDF exists without a CSV.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics
from .backtest import (
    buy_and_hold_drift,
    daily_rebalanced,
    monthly_rebalanced_shares,
    run_walk_forward,
)
from .config import Config
from .data import PriceData
from .estimation import (
    capm_expected_returns_equal_weight_proxy,
    estimate,
    ew_proxy_identity_ratio,
    sigma_by_name,
)
from .optimization import (
    Constraints,
    Problem,
    cross_validate,
    effective_n,
    frontier,
    herfindahl,
    max_feasible_return,
    min_volatility_cross_validate,
    solve_max_sharpe_cvxpy,
    solve_max_sharpe_slsqp,
)
from .strategies import equal_weight_rebalance, make_strategy
from .utils import TRADING_DAYS, get_logger

logger = get_logger("experiments")

SURVIVORSHIP_WARNING = (
    "Universe = 12 large caps that are index members TODAY, projected back to the "
    "start of the sample. Survivorship- and selection-biased; illustrative only."
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def build_problem(
    data: PriceData,
    cfg: Config,
    mu_method: str | None = None,
    sigma_method: str | None = None,
    max_weight: float | None = None,
    l2_lambda: float = 0.0,
    rf_annual: float | None = None,
) -> tuple[Problem, dict]:
    """Estimate on a window and package the result as a solvable problem."""
    est = estimate(cfg, data, mu_method=mu_method, sigma_method=sigma_method)
    problem = Problem(
        mu=est.mu,
        sigma=est.sigma,
        rf_annual=float(data.rf_annual.mean()) if rf_annual is None else rf_annual,
        constraints=Constraints(
            long_only=cfg.optimization.long_only,
            max_weight=cfg.optimization.max_weight if max_weight is None else max_weight,
            min_weight=cfg.optimization.min_weight,
        ),
        l2_lambda=l2_lambda,
    )
    return problem, est.diagnostics


def _weights_row(name: str, weights: pd.Series) -> dict:
    return {"variant": name, **{f"w_{k}": float(v) for k, v in weights.items()}}


def _summary_row(name: str, returns: pd.Series, rf_daily: pd.Series, benchmark_returns: pd.Series | None = None) -> dict:
    summary = metrics.performance_summary(
        returns, rf_daily.reindex(returns.index), benchmark_returns, label=name
    )
    return summary


# ---------------------------------------------------------------------------
# EDA: statistics that earn their place
# ---------------------------------------------------------------------------
def eda_summary(data: PriceData, cfg: Config) -> pd.DataFrame:
    """Per-asset distribution and regime statistics, with the caveat attached."""
    returns = data.returns
    rows = []
    for ticker in returns.columns:
        r = returns[ticker]
        rows.append(
            {
                "ticker": ticker,
                "cagr": metrics.cagr(r),
                "annual_volatility": metrics.annual_volatility(r),
                "sharpe_vs_tbill": metrics.sharpe_ratio(r, data.rf_daily()),
                "skew": float(r.skew()),
                "excess_kurtosis": float(r.kurt()),
                "worst_day": float(r.min()),
                "best_day": float(r.max()),
                "lag1_autocorrelation": float(r.autocorr(1)),
                "vol_covid_2020": float(r.loc["2020-02-15":"2020-04-30"].std() * np.sqrt(TRADING_DAYS)),
                "vol_2017": float(r.loc["2017-01-01":"2017-12-31"].std() * np.sqrt(TRADING_DAYS)),
                "max_drawdown": metrics.max_drawdown(r),
            }
        )
    frame = pd.DataFrame(rows).set_index("ticker")
    frame.attrs["caveat"] = SURVIVORSHIP_WARNING
    return frame


def rolling_regime_frame(data: PriceData, window: int = TRADING_DAYS) -> pd.DataFrame:
    """Rolling 252-day volatility of the equal-weight book and of SPY, plus drawdowns."""
    ew = data.returns.mean(axis=1)
    frame = pd.DataFrame(
        {
            "ew_rolling_vol": ew.rolling(window).std(ddof=1) * np.sqrt(TRADING_DAYS),
            "spy_rolling_vol": data.benchmark_returns.rolling(window).std(ddof=1) * np.sqrt(TRADING_DAYS),
            "ew_drawdown": metrics.drawdown_series(ew),
            "spy_drawdown": metrics.drawdown_series(data.benchmark_returns),
        }
    )
    return frame.dropna(how="all")


def correlation_regimes(data: PriceData) -> pd.DataFrame:
    """Average pairwise correlation by period - the diversification that evaporates in a crisis."""
    returns = data.returns
    periods = {
        "2015-2017": ("2015-01-01", "2017-12-31"),
        "2018-2019": ("2018-01-01", "2019-12-31"),
        "2020 COVID crash": ("2020-02-15", "2020-06-30"),
        "2021-2022": ("2021-01-01", "2022-12-31"),
        "2023-2026": ("2023-01-01", "2026-12-31"),
    }
    rows = []
    for label, (start, end) in periods.items():
        block = returns.loc[start:end]
        if len(block) < 20:
            continue
        corr = block.corr().to_numpy()
        n = corr.shape[0]
        off_diagonal = corr[~np.eye(n, dtype=bool)]
        rows.append(
            {
                "period": label,
                "start": start,
                "end": end,
                "observations": len(block),
                "mean_pairwise_correlation": float(off_diagonal.mean()),
                "min_pairwise_correlation": float(off_diagonal.min()),
                "mean_annual_volatility": float(block.std().mean() * np.sqrt(TRADING_DAYS)),
            }
        )
    return pd.DataFrame(rows).set_index("period")


# ---------------------------------------------------------------------------
# E1: covariance ablation (same mu)
# ---------------------------------------------------------------------------
def e1_sigma_ablation(data: PriceData, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sample vs Ledoit-Wolf vs OAS on identical means: weight distance and split-half stability."""
    baseline = "ledoit_wolf"
    rows = []
    split_rows = []
    weights: dict[str, pd.Series] = {}
    for sigma_method in ("sample", "ledoit_wolf", "oas"):
        problem, _ = build_problem(data, cfg, sigma_method=sigma_method)
        weights[sigma_method] = solve_max_sharpe_cvxpy(problem).weights

    for sigma_method in ("sample", "ledoit_wolf", "oas"):
        problem, diag = build_problem(data, cfg, sigma_method=sigma_method)
        result = solve_max_sharpe_cvxpy(problem)

        n = len(data.prices) // 2
        first = data.slice(end=data.prices.index[n].date().isoformat())
        second = data.slice(start=data.prices.index[n + 1].date().isoformat())
        w_first = solve_max_sharpe_cvxpy(build_problem(first, cfg, sigma_method=sigma_method)[0]).weights
        w_second = solve_max_sharpe_cvxpy(build_problem(second, cfg, sigma_method=sigma_method)[0]).weights

        rows.append(
            {
                "sigma": sigma_method,
                "condition_number": diag["condition_number"],
                "in_sample_sharpe_optimistic": result.objective,
                "l1_vs_ledoit_wolf": float(np.abs(result.weights - weights[baseline]).sum()),
                "max_weight": float(result.weights.max()),
                "max_weight_asset": str(result.weights.idxmax()),
                "effective_n": effective_n(result.weights),
                **_weights_row(sigma_method, result.weights),
            }
        )
        split_rows.append(
            {
                "sigma": sigma_method,
                "l1_first_half_vs_second_half": float(np.abs(w_first - w_second).sum()),
                "l1_first_half_vs_full": float(np.abs(w_first - result.weights).sum()),
                "l1_second_half_vs_full": float(np.abs(w_second - result.weights).sum()),
                "first_half_max_weight_asset": str(w_first.idxmax()),
                "second_half_max_weight_asset": str(w_second.idxmax()),
            }
        )
    frame = pd.DataFrame(rows)
    frame.attrs["mu_method"] = cfg.estimation.mu
    return frame, pd.DataFrame(split_rows)


# ---------------------------------------------------------------------------
# E2: expected-return ablation (same Sigma), including the CAPM negative control
# ---------------------------------------------------------------------------
def e2_mu_ablation(data: PriceData, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Weight sensitivity to the mean estimator, and the equal-weight-proxy proof.

    Returns ``(weights_table, cross_evaluated_sharpe, identity_check)``.
    """
    base = cfg.estimation.mu
    weights: dict[str, pd.Series] = {}
    rows = []
    diagnostics: dict[str, dict] = {}
    for mu_method in ("arithmetic", "geometric", "capm_spy", "capm_ew_proxy"):
        problem, diag = build_problem(data, cfg, mu_method=mu_method)
        result = solve_max_sharpe_cvxpy(problem)
        weights[mu_method] = result.weights
        diagnostics[mu_method] = diag
        rows.append(
            {
                "mu": mu_method,
                "in_sample_sharpe_optimistic": result.objective,
                "max_weight": float(result.weights.max()),
                "max_weight_asset": str(result.weights.idxmax()),
                "effective_n": effective_n(result.weights),
                "l1_vs_shipped": float(np.abs(result.weights - weights[base]).sum()) if base in weights else np.nan,
                "l1_vs_equal_weight": float(np.abs(result.weights - 1.0 / data.n_assets).sum()),
                **_weights_row(mu_method, result.weights),
            }
        )
    frame = pd.DataFrame(rows)

    # Cross-evaluation: score every weight vector under every input set (in-sample, optimistic).
    sharpe_rows = []
    for scoring_mu in ("arithmetic", "geometric", "capm_spy"):
        problem, _ = build_problem(data, cfg, mu_method=scoring_mu)
        row = {"scored_under_mu": scoring_mu}
        for name, w in weights.items():
            row[name] = problem.sharpe(w.reindex(problem.labels).to_numpy())
        sharpe_rows.append(row)
    cross = pd.DataFrame(sharpe_rows).set_index("scored_under_mu")

    # Identity check on the negative control. The proportionality
    # (mu - rf) proportional to Sigma @ 1 is EXACT only when the same covariance
    # matrix is used to build the CAPM betas and to invert for weights - i.e. the
    # sample covariance, which is what the proxy CAPM implicitly uses. Using a
    # shrunk covariance breaks the exact identity (we show that too) but leaves the
    # weights within a fraction of a percent of equal weight, which is why the trap
    # is invisible unless someone computes the distance to 1/N.
    rf = float(data.rf_annual.mean())
    ew_mu, _ = capm_expected_returns_equal_weight_proxy(data.returns, rf)
    identity_rows = []
    for sigma_label, sigma_matrix in (
        ("sample", sigma_by_name("sample", data.returns)),
        (cfg.estimation.sigma, sigma_by_name(cfg.estimation.sigma, data.returns)),
    ):
        identity = ew_proxy_identity_ratio(ew_mu, sigma_matrix, rf)
        for asset, ratio in identity["ratios"].items():
            identity_rows.append(
                {
                    "sigma_used_for_check": sigma_label,
                    "asset": asset,
                    "excess_mu_over_sigma_one": ratio,
                    "cv_across_assets": identity["cv"],
                    "is_exactly_proportional": identity["is_proportional"],
                }
            )
    return frame, cross, pd.DataFrame(identity_rows)


# ---------------------------------------------------------------------------
# E3: solver cross-validation on identical inputs
# ---------------------------------------------------------------------------
def e3_solver_agreement(data: PriceData, cfg: Config) -> pd.DataFrame:
    """Same inputs, three solvers: SLSQP multi-start, CVXPY/Clarabel, PyPortfolioOpt."""
    rows = []
    for mu_method, sigma_method in (
        ("capm_spy", "ledoit_wolf"),
        ("arithmetic", "sample"),
        ("geometric", "oas"),
    ):
        problem, diag = build_problem(data, cfg, mu_method=mu_method, sigma_method=sigma_method)
        payload = cross_validate(problem, n_starts=cfg.optimization.slsqp_starts, seed=cfg.project.seed)
        for solver, weights in payload["weights"].items():
            rows.append(
                {
                    "mu": mu_method,
                    "sigma": sigma_method,
                    "solver": solver,
                    "objective_sharpe": payload["objectives"][solver],
                    "status": payload["statuses"][solver],
                    "l1_vs_cvxpy": payload["pairwise"].get("slsqp_vs_cvxpy", {}).get("l1", 0.0)
                    if solver == "slsqp_multistart"
                    else (payload["pairwise"]["cvxpy_vs_pypfopt"]["l1"] if solver == "pypfopt" else 0.0),
                    "max_abs_vs_cvxpy": payload["pairwise"].get("slsqp_vs_cvxpy", {}).get("max_abs", 0.0)
                    if solver == "slsqp_multistart"
                    else (payload["pairwise"]["cvxpy_vs_pypfopt"]["max_abs"] if solver == "pypfopt" else 0.0),
                    "objective_spread_across_starts": payload["objective_spread_across_starts"],
                    "condition_number": diag["condition_number"],
                    "passed": payload["passed"],
                    **{f"w_{k}": float(v) for k, v in weights.items()},
                }
            )

    problem, _ = build_problem(data, cfg)
    min_vol_payload = min_volatility_cross_validate(problem, seed=cfg.project.seed)
    min_vol_weights = pd.Series(min_vol_payload["weights"]["cvxpy_clarabel"]).reindex(problem.labels)
    rows.append(
        {
            "mu": cfg.estimation.mu,
            "sigma": cfg.estimation.sigma,
            "solver": "min_volatility(slsqp vs cvxpy)",
            "objective_sharpe": problem.sharpe(min_vol_weights.to_numpy()),
            "status": str(min_vol_payload["statuses"]),
            "l1_vs_cvxpy": min_vol_payload["distance"]["l1"],
            "max_abs_vs_cvxpy": min_vol_payload["distance"]["max_abs"],
            "objective_spread_across_starts": 0.0,
            "condition_number": np.nan,
            "passed": min_vol_payload["passed"],
            **{f"w_{k}": float(v) for k, v in min_vol_payload["weights"]["cvxpy_clarabel"].items()},
        }
    )
    return pd.DataFrame(rows)


def e3_frontier_coverage(data: PriceData, cfg: Config) -> dict:
    """Frontier endpoints, solver statuses and Monte-Carlo best-Sharpe for the report."""
    problem, _ = build_problem(data, cfg)
    frame = frontier(problem, n_points=cfg.optimization.frontier_points)
    payload = {
        "n_points": len(frame),
        "all_optimal": bool((frame["status"] == "optimal").all()),
        "min_variance_return": float(frame.attrs["min_variance_return"]),
        "max_feasible_return": float(frame.attrs["max_feasible_return"]),
        "lp_max_return_check": float(max_feasible_return(problem)),
        "min_frontier_return": float(frame["expected_return"].min()),
        "max_frontier_return": float(frame["expected_return"].max()),
        "max_sharpe_on_frontier": float(frame["sharpe"].max()),
        "tangency_from_cvxpy": float(solve_max_sharpe_cvxpy(problem).objective),
        "endpoint_coverage_ok": bool(
            abs(frame["expected_return"].max() - frame.attrs["max_feasible_return"]) < 1e-6
        ),
    }
    return payload, frame


# ---------------------------------------------------------------------------
# E4: constraints and regularisation as decisions
# ---------------------------------------------------------------------------
def e4_constraints_grid(data: PriceData, cfg: Config) -> pd.DataFrame:
    """max-weight cap x L2-to-equal-weight: in-sample vs out-of-sample Sharpe, turnover, concentration."""
    rows = []
    for cap in cfg.experiments.max_weight_grid:
        for l2 in cfg.experiments.l2_grid:
            problem, _ = build_problem(data, cfg, max_weight=cap, l2_lambda=l2)
            in_sample = (
                solve_max_sharpe_slsqp(problem, n_starts=cfg.optimization.slsqp_starts, seed=cfg.project.seed)
                if l2 > 0
                else solve_max_sharpe_cvxpy(problem)
            )
            strategy = make_strategy(cfg, max_weight=cap, l2_lambda=l2, name=f"cap{cap:.2f}_l2{l2:.2f}")
            result = run_walk_forward(data, cfg, strategy, name=strategy.name)
            rf_daily = data.rf_daily()
            summary = metrics.performance_summary(
                result.returns_net, rf_daily.reindex(result.returns_net.index)
            )
            rows.append(
                {
                    "max_weight": cap,
                    "l2_lambda": l2,
                    "in_sample_sharpe_optimistic": in_sample.objective,
                    "out_of_sample_sharpe": summary["sharpe"],
                    "out_of_sample_cagr": summary["cagr"],
                    "out_of_sample_max_drawdown": summary["max_drawdown"],
                    "annual_turnover": result.annual_turnover,
                    "in_sample_effective_n": effective_n(in_sample.weights),
                    "in_sample_hhi": herfindahl(in_sample.weights),
                    "in_sample_max_weight": float(in_sample.weights.max()),
                    "n_nonzero": int((in_sample.weights > 1e-6).sum()),
                    "all_solves_succeeded": bool((pd.DataFrame(strategy.audit)["success"]).all()),
                }
            )
            logger.info(
                "E4 cap=%.2f l2=%.2f | IS Sharpe %.3f | OOS Sharpe %.3f | turnover %.0f%%",
                cap,
                l2,
                in_sample.objective,
                summary["sharpe"],
                100 * result.annual_turnover,
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# E5: walk-forward horse race
# ---------------------------------------------------------------------------
def _strategy_set(cfg: Config) -> dict[str, object]:
    return {
        "shipped (regularised max-Sharpe)": make_strategy(cfg, name="shipped"),
        "max-Sharpe unregularised (CAPM-SPY, LW)": make_strategy(
            cfg, max_weight=1.0, l2_lambda=0.0, name="max_sharpe_unregularised"
        ),
        "1/N (equal weight, same calendar)": equal_weight_rebalance,
        "min-variance (LW)": make_strategy(cfg, objective="min_volatility", name="min_vol"),
        "risk parity (LW)": make_strategy(cfg, objective="risk_parity", name="risk_parity"),
    }


def e5_horse_race(data: PriceData, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Gross/net walk-forward comparison against SPY and 1/N, with per-regime breakdowns."""
    rf_daily = data.rf_daily()
    strategies = _strategy_set(cfg)
    results = {}
    rows = []
    for name, rule in strategies.items():
        base = run_walk_forward(data, cfg, rule, name=name, cost_bps=0.0)
        results[name] = base
        for cost in cfg.experiments.cost_grid_bps:
            res = base if cost == 0.0 else run_walk_forward(data, cfg, rule, name=name, cost_bps=cost)
            bench = res.benchmark_value.pct_change().dropna()
            summary = metrics.performance_summary(
                res.returns_net, rf_daily.reindex(res.returns_net.index), bench, label=name
            )
            rows.append(
                {
                    "strategy": name,
                    "cost_bps": cost,
                    **{k: v for k, v in summary.items() if k != "label"},
                    "annual_turnover": res.annual_turnover,
                    "total_fees_paid": float(res.costs.sum()),
                    "n_rebalances": res.meta["n_rebalances"],
                }
            )
            if cost == cfg.backtest.cost_bps:
                results[name] = res

    # SPY buy-and-hold on the identical window (no rebalancing, no costs).
    reference = run_walk_forward(data, cfg, equal_weight_rebalance, name="calendar_reference", cost_bps=0.0)
    window = reference.returns_net.index
    spy = data.benchmark.pct_change().reindex(window).fillna(0.0)
    spy_summary = metrics.performance_summary(spy, rf_daily.reindex(window), label="SPY buy & hold")
    rows.append(
        {
            "strategy": "SPY buy & hold",
            "cost_bps": 0.0,
            **{k: v for k, v in spy_summary.items() if k != "label"},
            "annual_turnover": 0.0,
            "total_fees_paid": 0.0,
            "n_rebalances": 0,
        }
    )
    aggregate = pd.DataFrame(rows)

    # Per-regime: the crisis window is what a risk committee asks about first.
    regimes = {
        "2020 covid crash (Feb-Jun 2020)": ("2020-02-15", "2020-06-30"),
        "2020-2021 recovery": ("2020-07-01", "2021-12-31"),
        "2022 drawdown": ("2022-01-01", "2022-12-31"),
        "2023-2026": ("2023-01-01", "2026-12-31"),
    }
    regime_rows = []
    for label, (start, end) in regimes.items():
        for name, res in results.items():
            block = res.returns_net.loc[start:end]
            if len(block) < 10:
                continue
            summary = metrics.performance_summary(
                block, rf_daily.reindex(block.index), res.benchmark_value.pct_change().reindex(block.index)
            )
            regime_rows.append(
                {
                    "regime": label,
                    "strategy": name,
                    "cagr": summary["cagr"],
                    "annual_volatility": summary["annual_volatility"],
                    "sharpe": summary["sharpe"],
                    "max_drawdown": summary["max_drawdown"],
                    "information_ratio": summary.get("information_ratio", np.nan),
                }
            )
        block = spy.loc[start:end]
        if len(block) >= 10:
            summary = metrics.performance_summary(block, rf_daily.reindex(block.index))
            regime_rows.append(
                {
                    "regime": label,
                    "strategy": "SPY buy & hold",
                    "cagr": summary["cagr"],
                    "annual_volatility": summary["annual_volatility"],
                    "sharpe": summary["sharpe"],
                    "max_drawdown": summary["max_drawdown"],
                    "information_ratio": np.nan,
                }
            )
    regime_frame = pd.DataFrame(regime_rows)
    payload = {"results": results, "spy": spy}
    return aggregate, regime_frame, payload


# ---------------------------------------------------------------------------
# E6: accounting reconciliation (the NVDA-97% lesson)
# ---------------------------------------------------------------------------
def e6_accounting_reconciliation(data: PriceData, cfg: Config, weights: pd.Series) -> pd.DataFrame:
    """Same weights, three accountings: daily-reset, monthly rebalanced, buy-and-hold."""
    returns = data.returns
    daily = daily_rebalanced(returns, weights)
    daily_growth = float((1.0 + daily).prod())
    daily_turnover = _daily_reset_turnover(returns, weights)

    prices = data.prices
    monthly = monthly_rebalanced_shares(prices, weights, cost_bps=cfg.backtest.cost_bps)
    monthly_returns = monthly.pct_change().dropna()
    bh = buy_and_hold_drift(returns, weights)
    end_weights_bh = (weights * (prices.iloc[-1] / prices.iloc[0])) / float(
        (weights * (prices.iloc[-1] / prices.iloc[0])).sum()
    )
    end_weights_monthly = weights.copy()
    rows = [
        {
            "accounting": "daily rebalanced (theoretical, costless)",
            "final_growth": daily_growth,
            "cagr": metrics.cagr(daily),
            "annual_turnover": daily_turnover,
            "cost_bps": 0.0,
            "max_end_weight": float(weights.max()),
            "max_end_weight_asset": str(weights.idxmax()),
            "note": "what the original notebook reported as 'the backtest'",
        },
        {
            "accounting": "monthly rebalanced, share accounting",
            "final_growth": float(monthly.iloc[-1]),
            "cagr": metrics.cagr(monthly_returns),
            "annual_turnover": 12.0 * float(np.abs(weights.diff().fillna(weights)).sum()) / 2.0,
            "cost_bps": cfg.backtest.cost_bps,
            "max_end_weight": float(end_weights_monthly.max()),
            "max_end_weight_asset": str(end_weights_monthly.idxmax()),
            "note": "drift inside each month, costs on traded notional",
        },
        {
            "accounting": "buy and hold, shares never traded",
            "final_growth": float(bh.iloc[-1]),
            "cagr": metrics.cagr(bh.pct_change().dropna()),
            "annual_turnover": 0.0,
            "cost_bps": 0.0,
            "max_end_weight": float(end_weights_bh.max()),
            "max_end_weight_asset": str(end_weights_bh.idxmax()),
            "note": "the portfolio a discrete share order actually becomes",
        },
    ]
    frame = pd.DataFrame(rows)
    frame.attrs["end_weights_buy_and_hold"] = end_weights_bh.to_dict()
    return frame


def _daily_reset_turnover(returns: pd.DataFrame, weights: pd.Series) -> float:
    """Turnover implied by resetting to target weights every day (one-way, per year)."""
    w = weights.reindex(returns.columns).to_numpy()
    growth = (1.0 + returns).cumprod()
    values = growth.mul(w, axis=1)
    total = values.sum(axis=1)
    drifted = values.div(total, axis=0)
    traded = np.abs(drifted.shift(1).dropna() - w).sum(axis=1)
    return float(traded.sum() / (len(returns) / TRADING_DAYS))


# ---------------------------------------------------------------------------
# E7: risk-free-rate sensitivity
# ---------------------------------------------------------------------------
def e7_rf_sensitivity(data: PriceData, cfg: Config) -> pd.DataFrame:
    """Constant 0/2/4% vs the actual T-bill series: same inputs, different tangency."""
    rows = []
    sigma = estimate(cfg, data).sigma
    series_rf = float(data.rf_annual.mean())
    for label, rf in [
        ("series (13-week T-bill)", series_rf),
        ("constant 0%", 0.0),
        ("constant 2%", 0.02),
        ("constant 4%", 0.04),
    ]:
        problem, _ = build_problem(data, cfg, rf_annual=rf)
        result = solve_max_sharpe_cvxpy(problem)
        w = result.weights.to_numpy()
        vol = float(np.sqrt(w @ sigma.to_numpy() @ w))
        ret = float(estimate(cfg, data).mu.to_numpy() @ w)
        rows.append(
            {
                "rf_protocol": label,
                "rf_used": rf,
                "tangency_sharpe": result.objective,
                "tangency_expected_return": ret,
                "tangency_volatility": vol,
                # Same portfolio, scored under the shipped (series) protocol:
                "sharpe_scored_with_series_rf": (ret - series_rf) / vol,
                "max_weight": float(result.weights.max()),
                "max_weight_asset": str(result.weights.idxmax()),
            }
        )
    frame = pd.DataFrame(rows)
    frame["delta_sharpe_vs_series"] = frame["tangency_sharpe"] - frame.loc[0, "tangency_sharpe"]
    return frame


# ---------------------------------------------------------------------------
# E8: estimation-error stress (block bootstrap + split-half)
# ---------------------------------------------------------------------------
def e8_estimation_error(data: PriceData, cfg: Config) -> pd.DataFrame:
    """Stationary block bootstrap of the estimation window: how stable are the weights?

    Reports, per (estimator, cap): mean L1 distance from the point estimate, the
    worst-case distance, how often each asset takes the largest weight, and the
    implied Sharpe spread. This is the Michaud "error maximisation" diagnostic the
    original project acknowledged in prose but never measured.
    """
    rng = np.random.default_rng(cfg.project.seed)
    returns = data.returns
    block = 21
    reps = cfg.experiments.bootstrap_reps
    rows = []
    for mu_method, sigma_method, cap in (
        (cfg.estimation.mu, cfg.estimation.sigma, cfg.optimization.max_weight),
        ("arithmetic", "sample", 1.0),
        ("arithmetic", "sample", cfg.optimization.max_weight),
        ("geometric", "ledoit_wolf", cfg.optimization.max_weight),
    ):
        point_problem, _ = build_problem(data, cfg, mu_method=mu_method, sigma_method=sigma_method, max_weight=cap)
        point = solve_max_sharpe_cvxpy(point_problem).weights
        distances = []
        top_counts: dict[str, int] = {}
        sharpe_draws = []
        for _ in range(reps):
            sample = _block_bootstrap_frame(returns, rng, block)
            boot_data = _replace_returns(data, sample)
            try:
                problem, _ = build_problem(
                    boot_data, cfg, mu_method=mu_method, sigma_method=sigma_method, max_weight=cap
                )
                res = solve_max_sharpe_cvxpy(problem)
            except Exception:  # pragma: no cover - a bad draw is data, not a crash
                continue
            distances.append(float(np.abs(res.weights - point).sum()))
            sharpe_draws.append(res.objective)
            top = str(res.weights.idxmax())
            top_counts[top] = top_counts.get(top, 0) + 1
        rows.append(
            {
                "mu": mu_method,
                "sigma": sigma_method,
                "max_weight_cap": cap,
                "bootstrap_reps": len(distances),
                "mean_l1_from_point_estimate": float(np.mean(distances)),
                "p90_l1": float(np.quantile(distances, 0.90)),
                "max_l1": float(np.max(distances)),
                "sharpe_p05": float(np.quantile(sharpe_draws, 0.05)),
                "sharpe_p95": float(np.quantile(sharpe_draws, 0.95)),
                "most_frequent_top_asset": max(top_counts, key=top_counts.get),
                "top_asset_frequency": max(top_counts.values()) / max(len(distances), 1),
            }
        )
        logger.info("E8 %s/%s cap=%.2f done", mu_method, sigma_method, cap)
    return pd.DataFrame(rows)


def _block_bootstrap_frame(returns: pd.DataFrame, rng: np.random.Generator, block: int) -> pd.DataFrame:
    """Stationary block bootstrap: preserves short-range dependence and cross-sectional structure."""
    n = len(returns)
    indices: list[int] = []
    while len(indices) < n:
        start = int(rng.integers(0, n - block))
        indices.extend(range(start, start + block))
    indices = indices[:n]
    sample = returns.iloc[indices].copy()
    sample.index = returns.index  # keep the calendar for rf alignment
    return sample


def _replace_returns(data: PriceData, returns: pd.DataFrame) -> PriceData:
    """Rebuild a PriceData object from bootstrapped returns (prices re-based to 1.0)."""
    prices = (1.0 + returns).cumprod()
    prices.index.name = "Date"
    return PriceData(
        prices=prices,
        benchmark=(1.0 + returns.mean(axis=1)).cumprod(),
        rf_annual=data.rf_annual.reindex(prices.index).ffill().bfill(),
        meta={**data.meta, "bootstrap": True},
    )


# ---------------------------------------------------------------------------
# E9: VaR horse race
# ---------------------------------------------------------------------------
def e9_var_horse_race(oos_returns: pd.Series, cfg: Config) -> pd.DataFrame:
    """Historical vs parametric vs EWMA-scaled VaR, out-of-sample exception rates."""
    from .risk import risk_report

    report = risk_report(
        oos_returns,
        alpha_grid=cfg.risk.confidence,
        notional=cfg.risk.notional,
        window=TRADING_DAYS,
        halflife=cfg.risk.ewma_halflife,
    )
    rows = []
    for alpha_key, payload in report.items():
        for method in ("historical", "parametric", "ewma_parametric"):
            rows.append(
                {
                    "confidence_pct": int(alpha_key),
                    "method": method,
                    "horizon_days": 1,
                    "notional": cfg.risk.notional,
                    "in_sample_var_pct": payload.get(f"in_sample_{method}_var_pct", np.nan)
                    if method != "ewma_parametric"
                    else np.nan,
                    "in_sample_var_dollars": payload.get(f"{method}_var_dollars", np.nan),
                    "oos_exceedances": payload.get(f"{method}_exceedances", np.nan),
                    "oos_observations": payload.get(f"{method}_n_obs", np.nan),
                    "oos_exceedance_rate": payload.get(f"{method}_observed_rate", np.nan),
                    "expected_rate": payload.get(f"{method}_expected_rate", np.nan),
                    "kupiec_lr": payload.get(f"{method}_lr", np.nan),
                    "kupiec_p_value": payload.get(f"{method}_p_value", np.nan),
                    "kupiec_verdict": payload.get(f"{method}_verdict", ""),
                    "mean_excess_loss_dollars": payload.get(f"{method}_mean_excess_loss_dollars", np.nan),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# E10: allocation realism
# ---------------------------------------------------------------------------
def e10_allocation(data: PriceData, cfg: Config, weights: pd.Series) -> pd.DataFrame:
    """Continuous weights vs discrete shares at three account sizes."""
    from .allocation import allocation_sensitivity

    frame = allocation_sensitivity(data, weights, fee_bps=cfg.allocation.fee_bps)
    return frame.reset_index()


# ---------------------------------------------------------------------------
# Estimator comparison as a *strategy* comparison (out-of-sample Sharpe by estimator)
# ---------------------------------------------------------------------------
def e2b_estimator_oos(data: PriceData, cfg: Config) -> pd.DataFrame:
    """The honest version of "cross-validation": run each estimator through the same backtest."""
    rf_daily = data.rf_daily()
    rows = []
    for mu_method in ("arithmetic", "geometric", "capm_spy", "capm_ew_proxy"):
        strategy = make_strategy(cfg, mu_method=mu_method, name=f"oos_{mu_method}")
        res = run_walk_forward(data, cfg, strategy, name=strategy.name)
        summary = metrics.performance_summary(
            res.returns_net, rf_daily.reindex(res.returns_net.index), res.benchmark_value.pct_change()
        )
        rows.append(
            {
                "mu": mu_method,
                "out_of_sample_cagr": summary["cagr"],
                "out_of_sample_volatility": summary["annual_volatility"],
                "out_of_sample_sharpe": summary["sharpe"],
                "out_of_sample_max_drawdown": summary["max_drawdown"],
                "annual_turnover": res.annual_turnover,
            }
        )
    return pd.DataFrame(rows)
