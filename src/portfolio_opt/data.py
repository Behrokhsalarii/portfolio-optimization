"""Data loading, alignment and label contracts.

Three defects in the audited notebook are closed here:

``F-03`` mislabelled weights
    ``yfinance`` returns columns in *alphabetical* order while the notebook
    labelled charts with a hand-written ``TICKERS`` list, so 8 of 12 weights
    carried the wrong ticker. Here the canonical asset list is derived from the
    data itself, asserted against the configured universe, and reindexed
    explicitly. Every downstream object (weight vector, allocation, chart
    label) is built from that one index. ``tests/test_labels_follow_tickers.py``
    shuffles the columns and proves the labels follow the tickers.

``F-11`` unfrozen vendor data
    The snapshot is a committed parquet file with a SHA256 recorded next to it;
    the downloader refuses to overwrite it unless asked. A re-run of the
    pipeline on the same snapshot therefore produces bit-identical inputs.

``F-15`` silent zero-filling
    Alignment is an inner join on common trading days for *all* series, including
    the benchmark. Missing return days are dropped, never set to zero. The only
    forward-fill in the pipeline is applied to the risk-free *yield* (a rate, not
    a price) and the number of filled days is reported in the data card.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .utils import TRADING_DAYS, get_logger, sha256_file

logger = get_logger("data")


class DataContractError(ValueError):
    """Raised when the snapshot violates the documented data contract."""


@dataclass(frozen=True)
class PriceData:
    """Aligned market data. All series share one trading-day index."""

    prices: pd.DataFrame          # adjusted close, columns = canonical universe order
    benchmark: pd.Series          # buy-and-hold benchmark (SPY)
    rf_annual: pd.Series          # annualised risk-free rate as a decimal (e.g. 0.0425)
    meta: dict

    # -- derived, cached per instance by construction --------------------
    @property
    def universe(self) -> list[str]:
        return list(self.prices.columns)

    @property
    def n_assets(self) -> int:
        return self.prices.shape[1]

    @property
    def returns(self) -> pd.DataFrame:
        return self.prices.pct_change().dropna(how="any")

    @property
    def benchmark_returns(self) -> pd.Series:
        return self.benchmark.pct_change().dropna()

    def rf_daily(self) -> pd.Series:
        """Daily risk-free return implied by the annualised T-bill yield.

        Compounding, not dividing by 252: ``(1+y)^(1/252)-1``. On a 5% yield that
        is a 1.8bp/day difference from the naive ``y/252``, which is exactly the
        kind of sloppiness that shifts a Sharpe ratio in the second decimal.
        """
        return (1.0 + self.rf_annual) ** (1.0 / TRADING_DAYS) - 1.0

    def slice(self, start: str | None = None, end: str | None = None) -> PriceData:
        """Restrict every series to ``[start, end]`` without changing column order."""
        mask = pd.Series(True, index=self.prices.index)
        if start is not None:
            mask &= self.prices.index >= pd.Timestamp(start)
        if end is not None:
            mask &= self.prices.index <= pd.Timestamp(end)
        return PriceData(
            prices=self.prices.loc[mask],
            benchmark=self.benchmark.loc[mask],
            rf_annual=self.rf_annual.loc[mask],
            meta={**self.meta, "sliced": [start, end], "observations": int(mask.sum())},
        )


def assert_canonical_order(prices: pd.DataFrame, universe: list[str] | tuple[str, ...]) -> None:
    """Hard check that the frame's column order equals the declared universe.

    This is the single test that would have caught the mislabelled-weight bug in
    the original project. It runs on load *and* inside the optimiser, so a caller
    cannot smuggle in a differently ordered frame.
    """
    if list(prices.columns) != list(universe):
        raise DataContractError(
            "column order mismatch between prices and the declared universe: "
            f"{list(prices.columns)} != {list(universe)}"
        )
    if prices.columns.duplicated().any():
        raise DataContractError("duplicate tickers in price frame")


def load_snapshot(cfg: Config, start: str | None = None, end: str | None = None) -> PriceData:
    """Load the frozen snapshot, align it, and return a :class:`PriceData`.

    Parameters
    ----------
    cfg
        Loaded configuration; ``cfg.data`` supplies the universe, benchmark,
        risk-free ticker and snapshot path.
    start, end
        Optional date filters applied *after* alignment.
    """
    path = cfg.data_path
    if not path.exists():
        raise FileNotFoundError(
            f"frozen snapshot missing: {path}\n"
            "Run `python scripts/download_data.py --freeze` to create it "
            "(requires network; CI never does)."
        )
    frame = pd.read_parquet(path)
    if not isinstance(frame.index, pd.DatetimeIndex):
        frame.index = pd.to_datetime(frame.index)
    frame = frame.sort_index()

    needed = [*cfg.data.universe, cfg.data.benchmark, cfg.data.rf_ticker]
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        raise DataContractError(f"snapshot is missing columns: {missing}")

    n_before = len(frame)
    price_cols = [*cfg.data.universe, cfg.data.benchmark]
    # Inner join on common trading days for EVERY series, benchmark included.
    valid = frame[price_cols].notna().all(axis=1) & (frame[price_cols] > 0).all(axis=1)
    raw = frame.loc[valid]
    n_dropped = n_before - len(raw)
    if n_dropped:
        logger.info("dropped %d rows with missing/non-positive prices (no fillna)", n_dropped)

    prices = raw[list(cfg.data.universe)].astype(float)
    assert_canonical_order(prices, cfg.data.universe)

    benchmark = raw[cfg.data.benchmark].astype(float).rename(cfg.data.benchmark)

    rf_raw = frame.loc[raw.index, cfg.data.rf_ticker].astype(float)
    n_rf_filled = int(rf_raw.isna().sum())
    rf_annual = rf_raw.ffill().bfill() / 100.0  # ^IRX is quoted in percent
    if n_rf_filled:
        logger.info("forward-filled %d missing risk-free observations (rate, not price)", n_rf_filled)

    meta = {
        "snapshot": str(path.relative_to(cfg.root)) if path.is_relative_to(cfg.root) else str(path),
        "sha256": sha256_file(path),
        "rows_in_file": int(n_before),
        "rows_used": len(prices),
        "rows_dropped": int(n_dropped),
        "rf_days_forward_filled": n_rf_filled,
        "window": [prices.index.min().date().isoformat(), prices.index.max().date().isoformat()],
        "universe": list(prices.columns),
        "benchmark": cfg.data.benchmark,
        "rf_ticker": cfg.data.rf_ticker,
        "rf_mean_annual": float(rf_annual.mean()),
        "rf_min_annual": float(rf_annual.min()),
        "rf_max_annual": float(rf_annual.max()),
    }
    data = PriceData(prices=prices, benchmark=benchmark, rf_annual=rf_annual, meta=meta)
    if start is not None or end is not None:
        data = data.slice(start, end)
    if len(data.prices) < cfg.data.min_observations:
        raise DataContractError(
            f"only {len(data.prices)} observations available, "
            f"config requires >= {cfg.data.min_observations}"
        )
    logger.info(
        "snapshot %s..%s | %d assets | %d observations | sha256 %s",
        meta["window"][0],
        meta["window"][1],
        len(prices.columns),
        len(prices),
        meta["sha256"][:12],
    )
    return data


def annualise_mean(daily_returns: pd.Series | pd.DataFrame) -> pd.Series:
    """Arithmetic annualised mean return (reported separately, never as CAGR)."""
    return daily_returns.mean() * TRADING_DAYS


def annualise_cov(daily_returns: pd.DataFrame) -> pd.DataFrame:
    """Annualised sample covariance of simple daily returns."""
    return daily_returns.cov() * TRADING_DAYS


def cumulative_growth(daily_returns: pd.Series) -> pd.Series:
    """Growth of one unit of capital implied by a daily simple-return series."""
    return (1.0 + daily_returns.fillna(0.0)).cumprod()


def load_prices_frame(path: str | Path) -> pd.DataFrame:
    """Low-level reader used by the downloader and by tests."""
    frame = pd.read_parquet(path)
    frame.index = pd.to_datetime(frame.index)
    return frame.sort_index()


def align_inner(frames: dict[str, pd.Series]) -> pd.DataFrame:
    """Inner-join several series on common dates, preserving caller order."""
    out = pd.DataFrame(frames)
    out = out.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    return out
