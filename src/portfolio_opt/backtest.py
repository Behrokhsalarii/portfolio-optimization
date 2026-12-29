"""Walk-forward backtesting with share-level accounting.

Two structural differences from the audited notebook:

``F-04`` no look-ahead
    Weights at each rebalance date are estimated **only** from data available at
    that date's close (rolling 5-year window by default). ``tests/test_no_lookahead.py``
    corrupts every price after a rebalance date and asserts the weight vector for
    that date is unchanged.

``F-05`` accounting equals allocation
    The engine holds *share quantities*, so weights drift between rebalances exactly
    as they would in a real account, and each rebalance pays transaction costs on
    traded notional. The notebook multiplied a constant weight vector by daily
    returns, which silently rebalanced to target every day at zero cost (~275%/yr
    of turnover) and described the result as "the backtest". The three accountings
    (daily-reset, periodic rebalance, buy-and-hold) are reconciled in experiment E6
    instead of being conflated.

A ``BacktestResult`` therefore carries the value path, net and gross daily returns,
turnover, costs, the target weights, the *drifted* weights actually held before each
rebalance, and the benchmark path.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Config
from .data import PriceData
from .utils import TRADING_DAYS, get_logger

logger = get_logger("backtest")

RebalanceFn = Callable[[pd.Timestamp, PriceData], pd.Series]


@dataclass
class BacktestResult:
    """Everything a reviewer needs to re-derive the headline numbers."""

    name: str
    value: pd.Series                      # portfolio value, net of costs
    returns_net: pd.Series
    returns_gross: pd.Series
    benchmark_value: pd.Series
    turnover: pd.Series                   # one-way traded notional / pre-trade value
    costs: pd.Series                      # currency amount paid at each rebalance
    target_weights: pd.DataFrame          # decided weights, per rebalance date
    drifted_weights: pd.DataFrame         # weights actually held just before trading
    calendar: list[pd.Timestamp]
    meta: dict = field(default_factory=dict)
    solver_audit: pd.DataFrame | None = None   # every solve this run performed

    @property
    def annual_turnover(self) -> float:
        if self.turnover.empty:
            return 0.0
        years = len(self.returns_net) / TRADING_DAYS
        return float(self.turnover.sum() / years) if years > 0 else 0.0

    @property
    def total_cost_drag(self) -> float:
        """Difference in final growth between gross and net accounting."""
        return float(self.returns_gross.add(1).prod() - self.returns_net.add(1).prod())


def rebalance_dates(index: pd.DatetimeIndex, frequency: str, first: pd.Timestamp) -> list[pd.Timestamp]:
    """Last trading day of each month/quarter at or after ``first``."""
    if frequency not in {"monthly", "quarterly"}:
        raise ValueError(f"unsupported rebalance frequency: {frequency}")
    frame = pd.DataFrame(index=index)
    frame["period"] = index.to_period("M" if frequency == "monthly" else "Q")
    dates = frame.groupby("period", observed=True).apply(lambda g: g.index.max(), include_groups=False)
    return [pd.Timestamp(d) for d in dates if pd.Timestamp(d) >= first]


def estimation_window(data: PriceData, asof: pd.Timestamp, cfg: Config) -> PriceData:
    """Slice the estimation window ending *at* ``asof`` (inclusive) - never beyond it."""
    history = data.slice(end=asof.date().isoformat())
    if cfg.backtest.window_type == "rolling":
        n = cfg.backtest.window_years * TRADING_DAYS
        history = history.slice(start=history.prices.index[max(0, len(history.prices) - n - 1)].date().isoformat())
    return history


def first_eligible_date(data: PriceData, cfg: Config) -> pd.Timestamp:
    """Earliest date with enough history: ``window_years`` for rolling, 2 years for expanding."""
    required = cfg.backtest.window_years * TRADING_DAYS if cfg.backtest.window_type == "rolling" else 2 * TRADING_DAYS
    if len(data.prices) <= required:
        raise ValueError(f"need more than {required} observations to start the walk-forward")
    return pd.Timestamp(data.prices.index[required])


def run_walk_forward(
    data: PriceData,
    cfg: Config,
    rebalance_fn: RebalanceFn,
    name: str = "strategy",
    cost_bps: float | None = None,
    start: pd.Timestamp | None = None,
) -> BacktestResult:
    """Simulate the strategy with share accounting, drift and transaction costs.

    Parameters
    ----------
    rebalance_fn
        ``(date, history) -> target weights`` where ``history`` contains prices up to
        and including ``date``. It must return a Series indexed by
        ``history.universe``; the index is asserted here.
    cost_bps
        Overrides ``cfg.backtest.cost_bps`` (used by the cost-sensitivity experiment).
    """
    cost = cfg.backtest.cost_bps if cost_bps is None else float(cost_bps)
    first = start if start is not None else first_eligible_date(data, cfg)
    calendar = rebalance_dates(data.prices.index, cfg.backtest.rebalance, first)
    if not calendar:
        raise ValueError("no rebalance dates: check the estimation window against the data range")

    labels = data.universe
    prices = data.prices
    sim_dates = prices.index[prices.index >= calendar[0]]
    price_block = prices.loc[sim_dates]

    shares = np.zeros(len(labels))
    cash = float(cfg.backtest.initial_capital)
    values: list[float] = []
    targets: dict[pd.Timestamp, pd.Series] = {}
    drifted: dict[pd.Timestamp, pd.Series] = {}
    turnover: dict[pd.Timestamp, float] = {}
    costs: dict[pd.Timestamp, float] = {}

    calendar_set = set(calendar)
    # If the rebalance rule keeps an audit log (``Strategy`` does), capture only the
    # entries this run appends, so the provenance record belongs to *this* call.
    audit_log = getattr(rebalance_fn, "audit", None)
    audit_before = len(audit_log) if isinstance(audit_log, list) else 0

    for date in sim_dates:
        px = price_block.loc[date].to_numpy(dtype=float)
        if date in calendar_set:
            holdings_value = float(shares @ px)
            pre_trade_value = holdings_value + cash
            drifted_w = (shares * px) / pre_trade_value if pre_trade_value > 0 else np.zeros(len(labels))
            history = estimation_window(data, date, cfg)
            weights = rebalance_fn(date, history)
            if list(weights.index) != labels:
                raise ValueError(f"rebalance_fn returned weights with wrong labels on {date.date()}")
            w = weights.to_numpy(dtype=float)
            if not np.isclose(w.sum(), 1.0, atol=1e-6):
                raise ValueError(f"target weights do not sum to 1 on {date.date()}: {w.sum()}")

            deviate = float(np.abs(w - drifted_w).sum())
            if deviate < cfg.backtest.rebalance_band:
                w = drifted_w  # inside the no-trade band: hold what drifted

            target_value = pre_trade_value * w
            trade = target_value - shares * px
            cost_amount = cost / 1e4 * float(np.abs(trade).sum())
            shares = target_value / px
            cash = pre_trade_value - float(target_value.sum()) - cost_amount

            targets[date] = pd.Series(w, index=labels)
            drifted[date] = pd.Series(drifted_w, index=labels)
            turnover[date] = float(np.abs(trade).sum() / pre_trade_value) if pre_trade_value > 0 else 0.0
            costs[date] = cost_amount

        current = float(shares @ px) + cash
        values.append(current)

    value = pd.Series(values, index=sim_dates, name=name)
    returns_net = value.pct_change().dropna()
    # Gross counterfactual: the same target weights without cost deductions.
    gross = _gross_counterfactual(price_block, targets, cfg.backtest.initial_capital)
    benchmark_value = cfg.backtest.initial_capital * (1.0 + data.benchmark.pct_change().reindex(sim_dates).fillna(0.0)).cumprod()

    result = BacktestResult(
        name=name,
        value=value,
        returns_net=returns_net,
        returns_gross=gross.pct_change().dropna(),
        benchmark_value=benchmark_value,
        turnover=pd.Series(turnover),
        costs=pd.Series(costs),
        target_weights=pd.DataFrame(targets).T.sort_index(),
        drifted_weights=pd.DataFrame(drifted).T.sort_index(),
        calendar=calendar,
        meta={
            "cost_bps": cost,
            "rebalance": cfg.backtest.rebalance,
            "window_type": cfg.backtest.window_type,
            "window_years": cfg.backtest.window_years,
            "first_rebalance": calendar[0].date().isoformat(),
            "last_rebalance": calendar[-1].date().isoformat(),
            "n_rebalances": len(calendar),
            "rebalance_band": cfg.backtest.rebalance_band,
            "data_sha256": data.meta.get("sha256", ""),
        },
        solver_audit=(
            pd.DataFrame(audit_log[audit_before:]) if isinstance(audit_log, list) and len(audit_log) > audit_before else None
        ),
    )
    logger.info(
        "%s: %d rebalances, annual turnover %.1f%%, net growth %.3f",
        name,
        len(calendar),
        100 * result.annual_turnover,
        float((1 + returns_net).prod()),
    )
    return result


def _gross_counterfactual(
    price_block: pd.DataFrame,
    targets: dict[pd.Timestamp, pd.Series],
    initial_capital: float,
) -> pd.Series:
    """Same weights and same calendar, zero costs: isolates cost drag from strategy effect."""
    labels = list(price_block.columns)
    shares = np.zeros(len(labels))
    cash = float(initial_capital)
    values: list[float] = []
    for date in price_block.index:
        px = price_block.loc[date].to_numpy(dtype=float)
        if date in targets:
            pre = float(shares @ px) + cash
            w = targets[date].reindex(labels).to_numpy(dtype=float)
            target_value = pre * w
            shares = target_value / px
            cash = pre - float(target_value.sum())
        values.append(float(shares @ px) + cash)
    return pd.Series(values, index=price_block.index)


# ---------------------------------------------------------------------------
# Rebalance functions for the strategies in the horse race
# ---------------------------------------------------------------------------
def buy_and_hold_drift(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Buy-and-hold value path: no rebalancing, weights drift with prices."""
    w0 = weights.reindex(returns.columns).to_numpy(dtype=float)
    growth = (1.0 + returns).cumprod()
    return pd.Series(growth.to_numpy() @ w0, index=returns.index)


def daily_rebalanced(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """THEORETICAL ONLY: reset to target weights every day, costlessly.

    Kept because it is the accounting the original notebook used, and E6 quantifies
    how misleading it is (turnover ~275%/yr, no costs, no drift).
    """
    w = weights.reindex(returns.columns).to_numpy(dtype=float)
    return pd.Series(returns.to_numpy() @ w, index=returns.index)


def monthly_rebalanced_shares(
    prices: pd.DataFrame,
    weights: pd.Series,
    cost_bps: float = 0.0,
) -> pd.Series:
    """Share-accounted monthly rebalance on a fixed weight vector (E6 comparison)."""
    labels = list(prices.columns)
    w = weights.reindex(labels).to_numpy(dtype=float)
    calendar = set(rebalance_dates(prices.index, "monthly", prices.index[0]))
    shares = np.zeros(len(labels))
    cash = 1.0
    values: list[float] = []
    for date in prices.index:
        px = prices.loc[date].to_numpy(dtype=float)
        if date in calendar:
            pre = float(shares @ px) + cash
            target_value = pre * w
            trade = target_value - shares * px
            cost_amount = cost_bps / 1e4 * float(np.abs(trade).sum())
            shares = target_value / px
            cash = pre - float(target_value.sum()) - cost_amount
        values.append(float(shares @ px) + cash)
    return pd.Series(values, index=prices.index)


def walk_forward_weights(result: BacktestResult) -> pd.DataFrame:
    """Target weights with the rebalance dates as index - the audit trail for every number."""
    frame = result.target_weights.copy()
    frame.index.name = "rebalance_date"
    return frame
