"""Interactive explorer for the portfolio-optimisation study (Streamlit).

The app is a thin shell over ``src/portfolio_opt``: every number it shows is produced by
the same functions that generate the report, so a slider cannot silently disagree with
the PDF. It runs entirely on the frozen snapshot, which means it works offline and cannot
be invalidated by a vendor re-revision of history.

Run locally::

    streamlit run app/app.py

Reproducibility notes
---------------------
* Estimation is on the *full* sample, i.e. this is the in-sample problem. The app is a
  teaching tool for how the optimiser responds to its inputs; the out-of-sample evidence
  is in ``reports/report.pdf`` and is not something a slider can be tuned into existence.
* The CAPM-with-equal-weight-proxy estimator is included on purpose. It is a negative
  control that returns equal weights by construction; showing it next to the real
  estimators is the fastest way to explain the trap in the original project.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from portfolio_opt import experiments as ex
from portfolio_opt.allocation import allocate_shares
from portfolio_opt.config import load_config
from portfolio_opt.data import load_snapshot
from portfolio_opt.optimization import (
    frontier,
    max_feasible_return,
    portfolio_summary,
    solve_max_sharpe_cvxpy,
    solve_min_volatility_cvxpy,
)
from portfolio_opt.strategies import make_strategy, solve

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "default.yaml"

MU_CHOICES = {
    "CAPM with explicit SPY market (shipped)": "capm_spy",
    "Arithmetic mean": "arithmetic",
    "Geometric mean": "geometric",
    "CAPM with equal-weight proxy (negative control)": "capm_ew_proxy",
}
SIGMA_CHOICES = {
    "Ledoit-Wolf shrinkage (shipped)": "ledoit_wolf",
    "Sample covariance": "sample",
    "Oracle approximating shrinkage (OAS)": "oas",
}


@st.cache_resource(show_spinner="Loading the frozen price snapshot…")
def _config():
    return load_config(str(CONFIG_PATH), root=str(ROOT))


@st.cache_resource(show_spinner="Loading the frozen price snapshot…")
def _data():
    return load_snapshot(_config())


@st.cache_data(show_spinner="Estimating and solving…")
def _solve(mu_method: str, sigma_method: str, max_weight: float, l2_lambda: float) -> dict:
    """Solve the chosen problem and return everything the page needs as plain objects."""
    cfg, data = _config(), _data()
    problem, diagnostics = ex.build_problem(
        data, cfg, mu_method=mu_method, sigma_method=sigma_method, max_weight=max_weight, l2_lambda=l2_lambda
    )
    if l2_lambda > 0:
        strategy = make_strategy(cfg, mu_method=mu_method, sigma_method=sigma_method, max_weight=max_weight, l2_lambda=l2_lambda)
        result = solve(problem, strategy)
    else:
        result = solve_max_sharpe_cvxpy(problem)
    weights = result.weights
    summary = portfolio_summary(problem, weights)
    curve = frontier(problem, n_points=cfg.optimization.frontier_points)
    return {
        "weights": weights,
        "summary": summary,
        "curve": curve,
        "diagnostics": diagnostics,
        "rf": float(problem.rf_annual),
        "solver": result.status,
        "n_starts": getattr(result, "n_starts", 1),
        "max_feasible_return": float(max_feasible_return(problem)),
        "min_volatility": solve_min_volatility_cvxpy(problem).weights,
        "problem_ready": True,
    }


def _sidebar() -> dict:
    cfg = _config()
    data = _data()
    st.sidebar.header("Inputs")
    mu_label = st.sidebar.selectbox("Expected returns μ", list(MU_CHOICES), index=0)
    sigma_label = st.sidebar.selectbox("Covariance Σ", list(SIGMA_CHOICES), index=0)
    max_weight = st.sidebar.slider(
        "Maximum weight per asset", min_value=1.0 / data.n_assets, max_value=1.0, value=float(cfg.optimization.max_weight), step=0.01
    )
    l2_lambda = st.sidebar.select_slider("L2 shrinkage toward 1/N (λ)", options=[0.0, 0.25, 1.0, 2.5, 5.0], value=float(cfg.optimization.l2_lambda))
    capital = st.sidebar.number_input("Capital for the share order (USD)", min_value=1_000, max_value=10_000_000, value=100_000, step=10_000)
    st.sidebar.caption(
        f"Snapshot `{data.meta['sha256'][:12]}…`, {data.meta['window'][0]} → {data.meta['window'][1]}, "
        f"{data.n_assets} assets. Estimation window: the full sample (in-sample)."
    )
    return {
        "mu": MU_CHOICES[mu_label],
        "sigma": SIGMA_CHOICES[sigma_label],
        "max_weight": float(max_weight),
        "l2": float(l2_lambda),
        "capital": float(capital),
    }


def main() -> None:
    st.set_page_config(page_title="Portfolio optimisation under estimation error", layout="wide")
    st.title("Portfolio optimisation under estimation error")
    st.caption(
        "Twelve US large caps, 2015-2026, frozen hashed snapshot. This page solves the in-sample problem live; "
        "the walk-forward evidence is in `reports/report.pdf`."
    )
    choice = _sidebar()
    out = _solve(choice["mu"], choice["sigma"], choice["max_weight"], choice["l2"])
    weights: pd.Series = out["weights"]
    summary: dict = out["summary"]

    left, middle, right, far = st.columns(4)
    left.metric("Expected return (ann.)", f"{summary['expected_return']:.2%}")
    middle.metric("Volatility (ann.)", f"{summary['volatility']:.2%}")
    right.metric("Sharpe (in-sample)", f"{summary['sharpe']:.3f}")
    far.metric("Effective N", f"{summary['effective_n']:.2f}")

    if choice["mu"] == "capm_ew_proxy":
        st.warning(
            "**Negative control selected.** With the equal-weight proxy as the market, (mu - r_f) is proportional to Σ1, "
            "so the maximum-Sharpe portfolio is exactly 1/N for *any* data set. If the weights below look reassuringly "
            "diversified, that is the library default talking, not the market.",
            icon="⚠️",
        )
    if choice["l2"] > 0:
        st.info("L2 shrinkage is active: the problem is non-convex, so it is solved by multi-start SLSQP (8 deterministic starts).")

    col_a, col_b = st.columns([1.15, 1.0])
    with col_a:
        st.subheader("Weights")
        st.bar_chart(weights.sort_values(ascending=False), height=380, y_label="weight")
        st.caption(
            f"Largest weight {summary['max_weight']:.2%} · HHI {summary['hhi']:.4f} · "
            f"max feasible return under this cap {out['max_feasible_return']:.2%} · solver: {out['solver']}"
        )
    with col_b:
        st.subheader("Efficient frontier")
        curve: pd.DataFrame = out["curve"]
        chart = pd.DataFrame(
            {"volatility": curve["volatility"], "expected return": curve["expected_return"]}, index=curve.index
        )
        st.line_chart(chart, x="volatility", y="expected return", height=320, x_label="annualised volatility", y_label="expected return")
        st.caption(
            f"{len(curve)} constrained frontier points, all solved to optimality. "
            f"Risk-free rate used {out['rf']:.2%}. The frontier spans the feasible set under the slider cap."
        )

    st.subheader("Diagnostics")
    diagnostics = out["diagnostics"]
    cols = st.columns(3)
    cols[0].metric("Condition number of Σ", f"{diagnostics['condition_number']:.2f}")
    cols[1].metric("Assets", f"{len(weights)}")
    cols[2].metric("Non-zero weights", f"{int((weights > 1e-8).sum())}")
    with st.expander("Estimation detail"):
        st.json({key: (float(value) if isinstance(value, (int, float, np.floating)) else str(value)) for key, value in diagnostics.items()})

    st.subheader("Discrete share order")
    cfg = _config()
    try:
        allocation = allocate_shares(_data(), weights, replace(cfg.allocation, capital=choice["capital"]))
    except Exception as error:  # pragma: no cover - a user-facing guard, not a tested code path
        st.error(f"Could not build a share order: {error}")
        return
    order = allocation.to_frame()[["target_weight", "price_as_of", "target_value", "shares", "actual_weight", "weight_error"]]
    order.columns = ["target weight", "price", "target value", "shares", "actual weight", "error"]
    st.dataframe(
        order.style.format({"target weight": "{:.2%}", "price": "{:,.2f}", "target value": "${:,.0f}", "actual weight": "{:.2%}", "error": "{:+.4f}"}),
        use_container_width=True,
    )
    st.caption(
        f"Fees ${allocation.fees:,.2f} · invested ${allocation.invested:,.2f} · residual cash "
        f"${allocation.residual_cash:,.2f} ({allocation.residual_cash / allocation.capital:.2%}) · "
        f"L1 tracking error {allocation.tracking_error_l1:.4f}. Prices as of {allocation.as_of.date()}."
    )

    st.divider()
    st.caption(
        "The shipped configuration (CAPM-SPY μ, Ledoit-Wolf Σ, 10% cap, λ = 1) was chosen on out-of-sample "
        "stability, not on in-sample Sharpe. Nothing on this page can validate an estimator: for that, see the "
        "bootstrap experiment (E8) and the walk-forward horse race in the report."
    )


if __name__ == "__main__":
    main()
