"""From continuous weights to a share order you could actually send, dated and costed.

What the audited notebook did: ``get_latest_prices`` on a snapshot that ended
2024-12-31, integer shares, ``PORTFOLIO_VALUE = 100_000`` with no justification, a
``NaN``-to-``0`` cast that silently mixed "no price" with "zero position", no fees,
and no link back to the weights it had just optimised.

What this module does: prices **as of a declared date** (defaults to the last
session in the frozen snapshot and states it), fees in basis points, lot sizes,
residual cash reported separately, and the tracking error between the discrete
book and the continuous target. The output is stamped with the weights version,
the price date and the data hash so the order can be audited later.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import AllocationConfig
from .data import PriceData


class AllocationError(ValueError):
    """Raised when an allocation cannot be built from the supplied data."""


@dataclass(frozen=True)
class Allocation:
    """A discrete, costed share order plus its reconciliation to the target weights."""

    as_of: pd.Timestamp
    capital: float
    prices: pd.Series
    target_weights: pd.Series
    shares: pd.Series
    actual_weights: pd.Series
    residual_cash: float
    fees: float
    invested: float
    tracking_error_l1: float
    tracking_error_max: float
    meta: dict

    def to_frame(self) -> pd.DataFrame:
        frame = pd.DataFrame(
            {
                "target_weight": self.target_weights,
                "price_as_of": self.prices,
                "target_value": self.target_weights * self.capital,
                "shares": self.shares,
                "actual_value": self.shares * self.prices,
                "actual_weight": self.actual_weights,
                "weight_error": self.actual_weights - self.target_weights,
            }
        )
        frame.index.name = "ticker"
        return frame

    def summary(self) -> dict:
        return {
            "as_of": self.as_of.date().isoformat(),
            "capital": self.capital,
            "invested": self.invested,
            "residual_cash": self.residual_cash,
            "residual_cash_pct": self.residual_cash / self.capital,
            "fees": self.fees,
            "fees_bps_of_capital": 1e4 * self.fees / self.capital,
            "tracking_error_l1": self.tracking_error_l1,
            "tracking_error_max": self.tracking_error_max,
            "n_positions": int((self.shares > 0).sum()),
            "target_weights_version": self.meta.get("weights_version"),
            "price_date": self.meta.get("price_date"),
            "data_sha256": self.meta.get("data_sha256"),
        }


def prices_as_of(data: PriceData, as_of: str | pd.Timestamp | None = None) -> tuple[pd.Timestamp, pd.Series]:
    """Prices on or before ``as_of`` (never after), with the resolved date returned.

    The original project's "latest price" was silently the last row of a stale
    snapshot. Here the date is resolved explicitly and compared against the
    requested date so a stale price source is visible in the output rather than
    buried in a two-year-old file.
    """
    prices = data.prices
    if as_of is None:
        date = pd.Timestamp(prices.index[-1])
    else:
        requested = pd.Timestamp(as_of)
        eligible = prices.index[prices.index <= requested]
        if len(eligible) == 0:
            raise AllocationError(f"no prices at or before {requested.date()}")
        date = pd.Timestamp(eligible[-1])
    snapshot_last = pd.Timestamp(prices.index[-1])
    if (snapshot_last - date).days > 7:
        raise AllocationError(
            f"requested allocation date {date.date()} is {(snapshot_last - date).days} days before the "
            "snapshot's last session; supply prices from a live source before sending orders"
        )
    return date, prices.loc[date]


def allocate_shares(
    data: PriceData,
    target_weights: pd.Series,
    cfg: AllocationConfig,
    as_of: str | pd.Timestamp | None = None,
    weights_version: str | None = None,
) -> Allocation:
    """Build a discrete share order from target weights and dated prices.

    ``shares_i = floor(w_i * capital * (1 - buffer) / (p_i * lot)) * lot``

    Fees are charged on the invested notional, so cash usage is
    ``invested * (1 + fee_bps/1e4)``; whatever cannot be invested (rounding plus
    fees) stays in cash and is reported, never smeared back into the weights.
    """
    if list(target_weights.index) != data.universe:
        raise AllocationError("target weights must follow the canonical universe order")
    if not np.isclose(float(target_weights.sum()), 1.0, atol=1e-6):
        raise AllocationError(f"target weights sum to {target_weights.sum():.6f}, not 1")
    if (target_weights < -1e-12).any():
        raise AllocationError("negative weights are not supported by this allocator (long-only order)")

    date, price_row = prices_as_of(data, as_of)
    if (price_row <= 0).any() or price_row.isna().any():
        raise AllocationError("non-positive or missing prices on the allocation date")

    capital = float(cfg.capital)
    investable = capital * (1.0 - cfg.cash_buffer_pct)
    lots = np.floor((target_weights.to_numpy() * investable) / (price_row.to_numpy() * cfg.lot_size))
    shares = pd.Series((lots * cfg.lot_size).astype(int), index=target_weights.index, name="shares")
    actual_value = shares * price_row
    invested = float(actual_value.sum())
    fees = invested * cfg.fee_bps / 1e4
    residual_cash = capital - invested - fees
    if residual_cash < -1e-9:
        raise AllocationError("fees and rounding exceed available capital; lower the fee or the buffer")

    # Weights are computed on the post-fee account value: the cost of trading is
    # a real loss of capital, not a rounding artefact to be hidden in cash.
    account_value = invested + max(residual_cash, 0.0)
    actual_weights = actual_value / account_value
    error = actual_weights - target_weights
    return Allocation(
        as_of=date,
        capital=capital,
        prices=price_row,
        target_weights=target_weights,
        shares=shares,
        actual_weights=actual_weights,
        residual_cash=residual_cash,
        fees=fees,
        invested=invested,
        tracking_error_l1=float(np.abs(error).sum()),
        tracking_error_max=float(np.abs(error).max()),
        meta={
            "weights_version": weights_version or "unversioned",
            "price_date": date.date().isoformat(),
            "data_sha256": data.meta.get("sha256"),
            "fee_bps": cfg.fee_bps,
            "lot_size": cfg.lot_size,
        },
    )


def allocation_sensitivity(
    data: PriceData,
    target_weights: pd.Series,
    capital_grid: tuple[float, ...] = (10_000.0, 100_000.0, 1_000_000.0),
    fee_bps: float = 5.0,
    as_of: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Experiment E10: how much tracking error does a small account pay for granularity?"""
    rows = []
    for capital in capital_grid:
        cfg = AllocationConfig(capital=capital, fee_bps=fee_bps)
        alloc = allocate_shares(data, target_weights, cfg, as_of=as_of)
        row = alloc.summary()
        row["capital"] = capital
        rows.append(row)
    frame = pd.DataFrame(rows).set_index("capital")
    return frame
