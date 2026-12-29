"""Figures and table formatting.

One rule: **a chart label must come from the same object as the number it
describes**. Bars are drawn from a labelled ``Series`` (never from a bare array
plus a hand-written ticker list), which is exactly the failure that put 8 of 12
weights under the wrong ticker in the audited notebook.

Figures are written to ``reports/figures/`` and embedded by the report builder;
the same files are what the notebooks display.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: notebooks, CI and the report builder all use this

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import metrics
from .backtest import BacktestResult
from .utils import TRADING_DAYS, ensure_dir

PALETTE = {
    "shipped": "#1b3b6f",
    "unregularised": "#c8553d",
    "1/N": "#2a9d8f",
    "minvar": "#8d6e63",
    "riskparity": "#b08968",
    "spy": "#6c757d",
    "accent": "#e8b73a",
}
GRID = {"alpha": 0.3, "linestyle": ":", "linewidth": 0.6}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 130,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.5,
            "legend.frameon": False,
            "figure.autolayout": True,
        }
    )


def save(fig, path: str | Path) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# EDA
# ---------------------------------------------------------------------------
def plot_regimes(data, regime_frame: pd.DataFrame, path: str | Path) -> Path:
    _style()
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(regime_frame.index, 100 * regime_frame["ew_rolling_vol"], color=PALETTE["shipped"], lw=1.2, label="12-asset equal weight")
    axes[0].plot(regime_frame.index, 100 * regime_frame["spy_rolling_vol"], color=PALETTE["spy"], lw=1.2, label="SPY")
    axes[0].set_ylabel("rolling 252d vol (%)")
    axes[0].set_title("Volatility regimes (the 2020 shock is not an outlier to be smoothed away)")
    axes[0].legend(loc="upper right")
    axes[1].fill_between(regime_frame.index, 100 * regime_frame["ew_drawdown"], 0, color=PALETTE["accent"], alpha=0.6, label="equal weight")
    axes[1].plot(regime_frame.index, 100 * regime_frame["spy_drawdown"], color=PALETTE["spy"], lw=1.0, label="SPY")
    axes[1].set_ylabel("drawdown (%)")
    axes[1].set_title("Drawdowns on the same calendar")
    axes[1].legend(loc="lower left")
    fig.text(
        0.01,
        -0.01,
        "Universe: 12 current index members backfilled to 2015 - survivorship-biased; illustrative only.",
        fontsize=7,
        color="#444444",
    )
    return save(fig, path)


def plot_correlation_regimes(corr_frame: pd.DataFrame, path: str | Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(corr_frame.index, corr_frame["mean_pairwise_correlation"], color=PALETTE["shipped"])
    ax.set_ylabel("mean pairwise correlation")
    ax.set_title("Diversification is regime-dependent")
    for i, value in enumerate(corr_frame["mean_pairwise_correlation"]):
        ax.text(i, value + 0.005, f"{value:.2f}", ha="center", fontsize=8)
    ax.set_ylim(0, min(1.0, corr_frame["mean_pairwise_correlation"].max() * 1.35))
    return save(fig, path)


# ---------------------------------------------------------------------------
# The CAPM negative control
# ---------------------------------------------------------------------------
def plot_capm_negative_control(weights_proxy: pd.Series, weights_equal: pd.Series, identity: pd.DataFrame, path: str | Path) -> Path:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    labels = list(weights_proxy.index)
    x = np.arange(len(labels))
    axes[0].bar(x - 0.2, 100 * weights_equal.values, width=0.4, label="1/N", color=PALETTE["1/N"])
    axes[0].bar(x + 0.2, 100 * weights_proxy.values, width=0.4, label="CAPM(equal-weight proxy) max-Sharpe", color=PALETTE["unregularised"])
    axes[0].set_xticks(x, labels, rotation=90)
    axes[0].set_ylabel("weight (%)")
    axes[0].set_title("Negative control: the 'market' is the portfolio itself")
    axes[0].set_ylim(0, 100 * max(weights_proxy.max(), weights_equal.max()) * 1.35)
    axes[0].legend(fontsize=7, loc="upper center", ncol=2)

    sample_block = identity[identity["sigma_used_for_check"] == "sample"]
    axes[1].scatter(range(len(sample_block)), sample_block["excess_mu_over_sigma_one"], color=PALETTE["shipped"], s=18)
    axes[1].axhline(sample_block["excess_mu_over_sigma_one"].mean(), color=PALETTE["accent"], lw=1.2, ls="--")
    axes[1].set_xticks(range(len(sample_block)), list(sample_block["asset"]), rotation=90)
    axes[1].set_ylabel("(mu - rf) / (Sigma 1)")
    mean_ratio = float(sample_block["excess_mu_over_sigma_one"].mean())
    cv = float(sample_block["cv_across_assets"].iloc[0])
    axes[1].set_ylim(mean_ratio - 0.02, mean_ratio + 0.02)
    axes[1].set_title(f"Identity check: ratio constant at {mean_ratio:.4f} across 12 assets (CV {cv:.1e})")
    return save(fig, path)


# ---------------------------------------------------------------------------
# Frontier
# ---------------------------------------------------------------------------
def plot_frontier(
    frontier_frame: pd.DataFrame,
    cloud: pd.DataFrame,
    cml: pd.DataFrame,
    markers: dict[str, tuple[float, float]],
    path: str | Path,
    rf: float,
    unconstrained: pd.DataFrame | None = None,
) -> Path:
    """Two panels: the whole feasible set, and a zoom on the constrained arc we ship."""
    _style()
    n_panels = 2 if unconstrained is not None else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(7.2 * n_panels, 4.8))
    axes = np.atleast_1d(axes)

    ax = axes[0]
    ax.scatter(
        100 * cloud["volatility"],
        100 * cloud["expected_return"],
        s=2,
        alpha=0.14,
        color=PALETTE["spy"],
        label="Dirichlet-uniform cloud, no caps (visualisation only)",
    )
    if unconstrained is not None:
        ax.plot(
            100 * unconstrained["volatility"],
            100 * unconstrained["expected_return"],
            color=PALETTE["unregularised"],
            lw=1.6,
            label="frontier, long-only / no cap",
        )
    ax.plot(
        100 * frontier_frame["volatility"],
        100 * frontier_frame["expected_return"],
        color=PALETTE["shipped"],
        lw=2.4,
        label="frontier under shipped constraints (cap 10%)",
    )
    ax.plot(100 * cml["volatility"], 100 * cml["expected_return"], color=PALETTE["accent"], lw=1.3, ls="--", label="capital market line")
    ax.scatter([0], [100 * rf], color=PALETTE["accent"], s=25, zorder=5, label=f"risk-free ({100 * rf:.2f}%)")
    for name, (vol, ret) in markers.items():
        ax.scatter([100 * vol], [100 * ret], marker="*", s=150, zorder=6, label=name)
    ax.set_xlabel("annualised volatility (%)")
    ax.set_ylabel("annualised expected return (%)")
    ax.set_title("Both frontiers against an unconstrained cloud, and the CML")
    ax.legend(fontsize=7, loc="lower right")

    if unconstrained is not None and n_panels == 2:
        zoom = axes[1]
        pad_x = 0.12 * (frontier_frame["volatility"].max() - frontier_frame["volatility"].min())
        pad_y = 0.15 * (frontier_frame["expected_return"].max() - frontier_frame["expected_return"].min())
        zoom.plot(
            100 * frontier_frame["volatility"],
            100 * frontier_frame["expected_return"],
            color=PALETTE["shipped"],
            lw=2.4,
            label="parametric frontier (all solves optimal)",
        )
        zoom.plot(
            100 * cml["volatility"],
            100 * cml["expected_return"],
            color=PALETTE["accent"],
            lw=1.2,
            ls="--",
            label="capital market line",
        )
        for name, (vol, ret) in markers.items():
            zoom.scatter([100 * vol], [100 * ret], marker="*", s=150, zorder=6, label=name)
        zoom.set_xlim(
            100 * (frontier_frame["volatility"].min() - 2 * pad_x),
            100 * (frontier_frame["volatility"].max() + 4 * pad_x),
        )
        zoom.set_ylim(
            100 * (frontier_frame["expected_return"].min() - pad_y),
            100 * (frontier_frame["expected_return"].max() + 2 * pad_y),
        )
        zoom.set_xlabel("annualised volatility (%)")
        zoom.set_title("Zoom: the arc the constraints actually allow")
        zoom.legend(fontsize=7, loc="lower right")
    return save(fig, path)


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------
def plot_weight_comparison(weights: pd.DataFrame, path: str | Path, title: str) -> Path:
    """Grouped bars straight from a labelled frame: the label and the number cannot diverge."""
    _style()
    labels = list(weights.index)
    n_series = weights.shape[1]
    x = np.arange(len(labels))
    width = 0.8 / n_series
    fig, ax = plt.subplots(figsize=(10, 3.8))
    colors = [PALETTE["shipped"], PALETTE["unregularised"], PALETTE["1/N"], PALETTE["minvar"], PALETTE["riskparity"], PALETTE["accent"]]
    for i, column in enumerate(weights.columns):
        ax.bar(x + i * width, 100 * weights[column].values, width=width, label=str(column), color=colors[i % len(colors)])
    ax.set_xticks(x + width * (n_series - 1) / 2, labels, rotation=0)
    ax.set_ylabel("weight (%)")
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=min(n_series, 3))
    return save(fig, path)


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------
def plot_equity_curves(results: dict[str, BacktestResult], spy: pd.Series, path: str | Path, initial: float) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    colours = {
        "shipped (regularised max-Sharpe)": PALETTE["shipped"],
        "max-Sharpe unregularised (CAPM-SPY, LW)": PALETTE["unregularised"],
        "1/N (equal weight, same calendar)": PALETTE["1/N"],
        "min-variance (LW)": PALETTE["minvar"],
        "risk parity (LW)": PALETTE["riskparity"],
    }
    for name, res in results.items():
        ax.plot(res.value.index, res.value / initial, lw=1.5, label=name, color=colours.get(name))
    spy_value = initial * (1.0 + spy.fillna(0.0)).cumprod()
    ax.plot(spy_value.index, spy_value / initial, lw=1.3, ls="--", color=PALETTE["spy"], label="SPY buy & hold")
    ax.set_yscale("log")
    ax.set_ylabel("growth of $1 (log scale)")
    ax.set_title("Walk-forward out-of-sample equity curves, net of 10bps (log scale)")
    ax.legend(fontsize=7, loc="upper left")
    regimes = [("2020-02-15", "2020-06-30", "covid"), ("2022-01-01", "2022-12-31", "2022")]
    for start, end, label in regimes:
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color=PALETTE["spy"], alpha=0.10)
        ax.text(pd.Timestamp(start), ax.get_ylim()[0] * 1.05, label, fontsize=7, color="#555555")
    return save(fig, path)


def plot_rolling_sharpe(returns_shipped: pd.Series, spy_returns: pd.Series, rf_daily: pd.Series, path: str | Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(9, 3.4))
    rs = metrics.rolling_sharpe(returns_shipped, rf_daily.reindex(returns_shipped.index))
    rb = metrics.rolling_sharpe(spy_returns, rf_daily.reindex(spy_returns.index))
    ax.plot(rs.index, rs, lw=1.4, color=PALETTE["shipped"], label="shipped strategy")
    ax.plot(rb.index, rb, lw=1.2, color=PALETTE["spy"], label="SPY")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("rolling 1y Sharpe")
    ax.set_title("When the Sharpe ratio was earned (rolling 252-day, vs the T-bill series)")
    ax.legend(fontsize=8)
    return save(fig, path)


def plot_cost_sensitivity(aggregate: pd.DataFrame, path: str | Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for name, block in aggregate.groupby("strategy"):
        block = block.sort_values("cost_bps")
        ax.plot(block["cost_bps"], 100 * block["cagr"], marker="o", ms=3, lw=1.3, label=name)
    ax.set_xlabel("transaction cost (bps on traded notional, one side)")
    ax.set_ylabel("net CAGR (%)")
    ax.set_title("Cost sensitivity: turnover is a design choice, not a footnote")
    # The curves are almost flat, so a legend inside the axes sits on top of them; put it
    # underneath the plot where it cannot cover a data line.
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, frameon=False)
    ax.margins(x=0.02)
    fig.subplots_adjust(bottom=0.34)
    return save(fig, path)


def plot_accounting_reconciliation(accounting: pd.DataFrame, end_weights: dict, path: str | Path) -> Path:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    order = accounting.sort_values("final_growth")
    axes[0].barh(order["accounting"], order["final_growth"], color=[PALETTE["unregularised"], PALETTE["shipped"], PALETTE["1/N"]][: len(order)])
    for i, value in enumerate(order["final_growth"]):
        axes[0].text(value, i, f" {value:.1f}x", va="center", fontsize=8)
    axes[0].set_xlabel("final growth of $1")
    axes[0].set_title("Same weights, three accountings")
    weights = pd.Series(end_weights).sort_values(ascending=False)
    axes[1].bar(weights.index, 100 * weights.values, color=PALETTE["accent"])
    axes[1].set_ylabel("end weight (%)")
    axes[1].set_title("Buy-and-hold drift: the top name takes over")
    axes[1].tick_params(axis="x", rotation=90)
    return save(fig, path)


def plot_var_exceptions(returns: pd.Series, var_series: pd.Series, alpha: float, path: str | Path) -> Path:
    _style()
    losses = -returns
    breaches = losses > var_series
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(var_series.index, 100 * var_series, color=PALETTE["shipped"], lw=1.2, label=f"{int(alpha * 100)}% 1-day VaR forecast (historical, rolling 252d)")
    ax.scatter(losses.index[breaches], 100 * losses[breaches], s=9, color=PALETTE["unregularised"], label=f"exceedances ({int(breaches.sum())})")
    ax.plot(losses.index, 100 * losses, color=PALETTE["spy"], lw=0.5, alpha=0.5, label="daily loss")
    ax.set_ylabel("loss (% of portfolio)")
    ax.set_title("VaR is only risk analytics if the breaches are counted")
    ax.legend(fontsize=7, loc="upper left")
    return save(fig, path)


def plot_bootstrap_stability(stability: pd.DataFrame, path: str | Path) -> Path:
    _style()
    labels = [f"{row.mu}/{row.sigma}\ncap {row.max_weight_cap:.2f}" for row in stability.itertuples()]
    x = np.arange(len(stability))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.bar(x - 0.2, stability["mean_l1_from_point_estimate"], width=0.4, color=PALETTE["shipped"], label="mean L1 drift from point estimate")
    ax.bar(x + 0.2, stability["max_l1"], width=0.4, color=PALETTE["unregularised"], label="worst case L1")
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_ylabel("L1 weight distance")
    ax.set_title("Estimation-error stress: unconstrained optimisation is not reproducible week to week")
    ax.legend(fontsize=7)
    return save(fig, path)


# ---------------------------------------------------------------------------
# Markdown tables (no tabulate dependency, GitHub-flavoured)
# ---------------------------------------------------------------------------
def to_markdown(frame: pd.DataFrame, floatfmt: str = ".4f", max_rows: int | None = None) -> str:
    """Render a DataFrame as a GitHub markdown table with fixed float formatting."""
    block = frame if max_rows is None else frame.head(max_rows)
    headers = [str(c) for c in block.columns]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for _, row in block.iterrows():
        cells = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                if np.isnan(value):
                    cells.append("")
                else:
                    cells.append(format(float(value), floatfmt))
            elif isinstance(value, (int, np.integer)):
                cells.append(str(int(value)))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def year_table(returns: pd.Series, benchmark: pd.Series, rf_daily: pd.Series) -> pd.DataFrame:
    """Calendar-year OOS metrics - the table a portfolio committee actually reads."""
    rows = []
    for year, block in returns.groupby(returns.index.year):
        bench = benchmark.reindex(block.index)
        row = {
            "year": int(year),
            "days": len(block),
            "strategy_return": float((1 + block).prod() - 1),
            "benchmark_return": float((1 + bench).prod() - 1),
            "strategy_sharpe": metrics.sharpe_ratio(block, rf_daily.reindex(block.index)),
            "strategy_max_drawdown": metrics.max_drawdown(block),
        }
        rows.append(row)
    return pd.DataFrame(rows).set_index("year")


def trading_days_per_year(values: pd.Series) -> float:
    return len(values) / max(len(values) / TRADING_DAYS, 1e-9)
