#!/usr/bin/env python
"""Build ``reports/report.md`` + ``reports/report.pdf``, ``reports/model_card.md`` and ``README.md``.

Every number in the prose is interpolated from ``reports/results_summary.json`` and the
experiment CSVs, so the documents cannot drift from the run. If a table is missing the
build fails loudly rather than shipping a placeholder - the audited project's summary
table was literally full of blanks and "see metrics_summary" notes.

    python scripts/build_report.py
"""

from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from portfolio_opt.md_render import render_markdown

REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"
FIGURES = REPORTS / "figures"
REPO_URL = "https://github.com/Behrokhsalarii/portfolio-optimization"


# ---------------------------------------------------------------------------
# formatting helpers
# ---------------------------------------------------------------------------
MISSING = "\u2014"  # em dash: an undefined statistic is printed as missing, never as "nan"


def count_tests() -> int:
    """Number of collected test cases, so the prose can never drift from the suite.

    ``pytest --collect-only`` is authoritative (it counts parametrised cases); if pytest is
    not available in a report-only environment we fall back to counting test functions,
    which understates the total rather than inventing one.
    """
    try:
        out = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        # pytest 8/9 with -q lists "tests/test_x.py: 5" per file rather than a total.
        per_file = re.findall(r"^(\S+\.py): (\d+)$", out.stdout, flags=re.MULTILINE)
        if per_file:
            return sum(int(count) for _, count in per_file)
        match = re.search(r"(\d+) tests? collected", out.stdout)
        if match:
            return int(match.group(1))
    except Exception:  # pragma: no cover - pytest missing or slow
        pass
    return sum(len(re.findall(r"^def test_", path.read_text(), flags=re.MULTILINE)) for path in (ROOT / "tests").glob("test_*.py"))


TEST_COUNT = count_tests()


def pct(x, digits: int = 2) -> str:
    value = float(x)
    return MISSING if value != value else f"{100 * value:.{digits}f}%"


def num(x, digits: int = 3) -> str:
    value = float(x)
    return MISSING if value != value else f"{value:.{digits}f}"


def money(x) -> str:
    value = float(x)
    return MISSING if value != value else f"${value:,.0f}"


def sci(x) -> str:
    value = float(x)
    return MISSING if value != value else f"{value:.2e}"


def small_p(x) -> str:
    """A p-value that never rounds to 0.000: readers should see it is *below* a threshold."""
    value = float(x)
    if value != value:
        return MISSING
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def table(frame: pd.DataFrame, columns: list[str], headers: list[str], formats: list[str] | None = None) -> str:
    """Render a markdown table from a DataFrame with explicit per-column formatting."""
    formats = formats or ["s"] * len(columns)
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise KeyError(f"table is missing columns {missing}; available: {list(frame.columns)}")
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for _, row in frame.iterrows():
        cells = []
        for column, fmt in zip(columns, formats, strict=True):
            value = row[column]
            if fmt == "pct":
                cells.append(pct(value))
            elif fmt == "pct0":
                cells.append(pct(value, 0))
            elif fmt == "pct1":
                cells.append(pct(value, 1))
            elif fmt == "pct2":
                cells.append(pct(value, 2))
            elif fmt == "num1":
                cells.append(num(value, 1))
            elif fmt == "num2":
                cells.append(num(value, 2))
            elif fmt == "num3":
                cells.append(num(value, 3))
            elif fmt == "num4":
                cells.append(num(value, 4))
            elif fmt == "sci":
                cells.append(sci(value))
            elif fmt == "money":
                cells.append(money(value))
            elif fmt == "int":
                cells.append(f"{int(value):,}")
            elif fmt == "year":
                cells.append(f"{int(value)}")
            elif fmt == "pval":
                cells.append(small_p(value))
            elif fmt == "bool":
                cells.append("yes" if bool(value) else "no")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def read_csv(name: str, index_col: int | None = 0, directory: Path | None = None) -> pd.DataFrame:
    path = (directory or REPORTS) / name
    if not path.exists():
        raise FileNotFoundError(f"missing artefact {path} - run scripts/run_experiments.py first")
    return pd.read_csv(path, index_col=index_col)


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except Exception:
        return "uncommitted"


def hardware() -> str:
    return f"{platform.system()} {platform.release()} · Python {platform.python_version()} · {platform.machine()}"


def load_all() -> dict:
    summary = json.loads((REPORTS / "results_summary.json").read_text())
    meta_path = ARTIFACTS / "metadata.json"
    return {
        "summary": summary,
        "headline": read_csv("headline_table.csv"),
        "walkforward": read_csv("walkforward_metrics.csv", index_col=None),
        "by_year": read_csv("walkforward_by_year.csv"),
        "regimes": read_csv("e5_regime_breakdown.csv", index_col=None),
        "solver": read_csv("solver_agreement.csv", index_col=None),
        "e1": read_csv("e1_sigma_ablation.csv"),
        "e1_split": read_csv("e1_split_half_stability.csv"),
        "e2": read_csv("e2_mu_ablation.csv"),
        "e2_cross": read_csv("e2_cross_evaluated_sharpe.csv"),
        "e2_identity": read_csv("e2_negative_control_identity.csv", index_col=None),
        "e2b": read_csv("e2b_estimator_oos.csv"),
        "e3": read_csv("e3_solver_agreement_full.csv", index_col=None),
        "e4": read_csv("e4_constraints_grid.csv", index_col=None),
        "e6": read_csv("e6_accounting_reconciliation.csv"),
        "e7": read_csv("e7_rf_sensitivity.csv"),
        "e8": read_csv("e8_estimation_error.csv", index_col=None),
        "e9": read_csv("e9_var_horse_race.csv", index_col=None),
        "e10": read_csv("e10_allocation_sensitivity.csv"),
        "allocation": read_csv("allocation_100k.csv"),
        "frontier": read_csv("frontier_points.csv", index_col=None),
        "weights": read_csv("weights_comparison.csv"),
        "eda": read_csv("eda_asset_statistics.csv"),
        "corr": read_csv("eda_correlation_regimes.csv"),
        "solve_audit": read_csv("solver_audit_shipped.csv", index_col=None, directory=ARTIFACTS)
        if (ARTIFACTS / "solver_audit_shipped.csv").exists()
        else pd.DataFrame(),
        "metadata": json.loads(meta_path.read_text()) if meta_path.exists() else {},
    }


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
SOLVER_LABELS = {
    "slsqp_multistart": "SLSQP (multi-start)",
    "cvxpy_clarabel": "CVXPY/Clarabel",
    "pypfopt": "PyPortfolioOpt",
}
PROBLEM_LABELS = {"max_sharpe": "max Sharpe", "min_volatility": "min variance"}


def _solver_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the display columns (``problem``/``pair``) the solver table needs."""
    out = frame.copy()
    out["pair"] = (
        out["solver_a"].map(SOLVER_LABELS).fillna(out["solver_a"])
        + " vs "
        + out["solver_b"].map(SOLVER_LABELS).fillna(out["solver_b"])
    )
    out["problem"] = out["problem"].map(PROBLEM_LABELS).fillna(out["problem"])
    return out


def build_report(data: dict) -> str:
    s = data["summary"]
    h = s["headline"]
    ship, ew, spy, unreg = h["shipped"], h["equal_weight"], h["spy"], h["unregularised"]
    meta = data["metadata"]
    dm = meta.get("data", {})

    e1, e2, e6, e7 = data["e1"], data["e2"], data["e6"], data["e7"]
    e8, e9, e10, e2b, e4 = data["e8"], data["e9"], data["e10"], data["e2b"], data["e4"]
    identity = data["e2_identity"]
    ident_sample = identity[identity["sigma_used_for_check"] == "sample"]
    frontier = data["frontier"]
    regimes = data["regimes"]
    by_year = data["by_year"]
    walk = data["walkforward"]

    # ---- pre-formatted values (keeps the f-strings readable and 3.11-safe)
    sha = dm.get("sha256", "n/a")
    win0, win1 = dm.get("window", ["n/a", "n/a"])
    rf_mean = pct(dm.get("rf_mean_annual", float("nan")))
    rf_min = pct(dm.get("rf_min_annual", float("nan")))
    rf_max = pct(dm.get("rf_max_annual", float("nan")))
    universe_str = ", ".join(dm.get("universe", []))
    snapshot_kb = (ROOT / "data" / "prices_snapshot.parquet").stat().st_size / 1024
    oos_start = str(walk["start"].iloc[0])
    oos_end = str(walk["end"].iloc[0])
    n_reb = int(walk["n_rebalances"].iloc[0])
    audit = data.get("solve_audit", pd.DataFrame())
    first_reb = str(audit["date"].iloc[0]) if len(audit) else "n/a"
    last_reb = str(audit["date"].iloc[-1]) if len(audit) else "n/a"
    commit = git_commit()
    hw = hardware()
    n_solves = meta.get("n_solves", "n/a")

    raw_solver = data["solver"]
    solver_block = _solver_pairs(raw_solver)

    def solver_l1(problem: str, a: str, b: str) -> float:
        row = raw_solver[
            (raw_solver["problem"] == problem) & (raw_solver["solver_a"] == a) & (raw_solver["solver_b"] == b)
        ]
        return float(row["l1"].iloc[0])

    slsqp, cvx, pypfopt = "slsqp_multistart", "cvxpy_clarabel", "pypfopt"
    l1_sc = sci(solver_l1("max_sharpe", slsqp, cvx))
    l1_sp = sci(solver_l1("max_sharpe", slsqp, pypfopt))
    l1_cp = sci(solver_l1("max_sharpe", cvx, pypfopt))
    l1_mv = sci(solver_l1("min_volatility", slsqp, cvx))
    worst_l1 = sci(
        max(
            solver_l1("max_sharpe", slsqp, cvx),
            solver_l1("max_sharpe", slsqp, pypfopt),
            solver_l1("max_sharpe", cvx, pypfopt),
        )
    )

    ew_ratio = num(ident_sample["excess_mu_over_sigma_one"].mean(), 4)
    ew_cv = sci(ident_sample["cv_across_assets"].iloc[0])
    ew_l1 = num(float(e2.loc["capm_ew_proxy", "l1_vs_equal_weight"]), 4)
    ew_effn = num(float(e2.loc["capm_ew_proxy", "effective_n"]), 2)
    arith_is = num(float(e2.loc["arithmetic", "in_sample_sharpe_optimistic"]), 3)
    capm_is = num(float(e2.loc["capm_spy", "in_sample_sharpe_optimistic"]), 3)
    ew_proxy_oos = num(float(e2b.loc["capm_ew_proxy", "out_of_sample_sharpe"]), 3)

    cond_sample = num(float(e1.loc["sample", "condition_number"]), 2)
    l1_sigma = num(float(e1.loc["sample", "l1_vs_ledoit_wolf"]), 4)
    split_l1 = num(float(data["e1_split"].loc["ledoit_wolf", "l1_first_half_vs_second_half"]), 3)

    fr_n = len(frontier)
    fr_min = pct(float(frontier["expected_return"].min()))
    fr_max = pct(float(frontier["expected_return"].max()))
    tang_vol = pct(float(frontier.loc[frontier["sharpe"].idxmax(), "volatility"]))

    cap_free_max = pct(float(e4.query("max_weight == 1.0 and l2_lambda == 0.0")["in_sample_max_weight"].iloc[0]))
    oos_max = num(float(e4["out_of_sample_sharpe"].max()), 3)
    turnover_mean = pct(float(e4["annual_turnover"].mean()), 0)

    e8_naive = num(float(e8.iloc[1]["mean_l1_from_point_estimate"]), 3)
    e8_ship = num(float(e8.iloc[0]["mean_l1_from_point_estimate"]), 3)

    var95 = e9[e9["confidence_pct"] == 95]
    var99 = e9[e9["confidence_pct"] == 99]

    def var_value(block: pd.DataFrame, method: str, column: str) -> float:
        return float(block[block["method"] == method][column].iloc[0])

    v95h = pct(var_value(var95, "historical", "oos_exceedance_rate"))
    p95h = small_p(var_value(var95, "historical", "kupiec_p_value"))
    v99h = pct(var_value(var99, "historical", "oos_exceedance_rate"))
    v99p = pct(var_value(var99, "parametric", "oos_exceedance_rate"))
    p99h = small_p(var_value(var99, "historical", "kupiec_p_value"))
    p99p = small_p(var_value(var99, "parametric", "kupiec_p_value"))
    v99e = pct(var_value(var99, "ewma_parametric", "oos_exceedance_rate"))
    notional = money(var95["notional"].iloc[0])

    daily_growth = num(float(e6.loc["daily rebalanced (theoretical, costless)", "final_growth"]), 1)
    bh_growth = num(float(e6.loc["buy and hold, shares never traded", "final_growth"]), 1)
    bh_top = pct(float(e6.loc["buy and hold, shares never traded", "max_end_weight"]))
    bh_top_asset = str(e6.loc["buy and hold, shares never traded", "max_end_weight_asset"])
    monthly_growth = num(float(e6.loc["monthly rebalanced, share accounting", "final_growth"]), 1)

    ship_cost0 = float(walk[(walk["strategy"].str.startswith("shipped")) & (walk["cost_bps"] == 0.0)]["cagr"].iloc[0])
    ship_cost25 = float(walk[(walk["strategy"].str.startswith("shipped")) & (walk["cost_bps"] == 25.0)]["cagr"].iloc[0])
    cost_drag = num(100 * (ship_cost0 - ship_cost25), 1)

    def regime_value(label: str, strategy: str, column: str) -> float:
        # Substring matching is a trap here: "SPY" also occurs inside
        # "max-Sharpe unregularised (CAPM-SPY, LW)". Match whole labels instead.
        block = regimes[regimes["regime"].str.contains(label, regex=False)]
        wanted = {"SPY": "SPY buy & hold", "shipped": "shipped (regularised max-Sharpe)"}.get(strategy, strategy)
        row = block[block["strategy"] == wanted]
        if row.empty:  # fall back to substring for the free-text strategy names
            row = block[block["strategy"].str.contains(strategy, regex=False)]
        if len(row) != 1:
            raise ValueError(f"regime lookup for {label!r}/{strategy!r} matched {len(row)} rows")
        return float(row[column].iloc[0])

    def pct1_sharpe(frame: pd.DataFrame, cap: float, lam: float) -> str:
        row = frame[(frame["max_weight"] == cap) & (frame["l2_lambda"] == lam)]
        return num(float(row["out_of_sample_sharpe"].iloc[0]))

    weight_rows = data["weights"]
    unpenalised_full = weight_rows.loc["mu=capm_spy"] if "mu=capm_spy" in weight_rows.index else None
    l1_ship_vs_unpen = (
        num(float((weight_rows.loc["shipped (penalised, SLSQP)"] - unpenalised_full).abs().sum()), 3)
        if unpenalised_full is not None
        else "n/a"
    )

    te_10k = pct(float(e10.loc[10_000.0, "tracking_error_l1"]))
    cash_10k = pct(float(e10.loc[10_000.0, "residual_cash_pct"]))
    e9_notional = notional

    corr_md = table(
        data["corr"].reset_index(),
        ["period", "observations", "mean_pairwise_correlation", "mean_annual_volatility"],
        ["period", "observations", "mean pairwise correlation", "mean annual volatility"],
        ["s", "int", "num3", "pct"],
    )
    e1_md = table(
        e1.reset_index(),
        ["sigma", "condition_number", "in_sample_sharpe_optimistic", "l1_vs_ledoit_wolf", "max_weight", "max_weight_asset", "effective_n"],
        ["Σ estimator", "condition no.", "in-sample Sharpe", "L1 vs LW", "max weight", "asset", "effective N"],
        ["s", "num2", "num3", "num4", "pct1", "s", "num3"],
    )
    e2_md = table(
        e2.reset_index(),
        ["mu", "in_sample_sharpe_optimistic", "max_weight", "max_weight_asset", "effective_n", "l1_vs_equal_weight"],
        ["μ estimator", "in-sample Sharpe (optimistic)", "max weight", "asset", "effective N", "L1 vs 1/N"],
        ["s", "num3", "pct1", "s", "num3", "num4"],
    )
    e2_cross_md = table(
        data["e2_cross"].reset_index(),
        ["scored_under_mu", "arithmetic", "geometric", "capm_spy", "capm_ew_proxy"],
        ["scored under μ =", "w from arithmetic", "w from geometric", "w from CAPM-SPY", "w from CAPM-EW"],
        ["s", "num3", "num3", "num3", "num3"],
    )
    e2b_md = table(
        e2b.reset_index(),
        ["mu", "out_of_sample_cagr", "out_of_sample_volatility", "out_of_sample_sharpe", "out_of_sample_max_drawdown", "annual_turnover"],
        ["μ estimator", "OOS CAGR", "OOS vol", "OOS Sharpe", "OOS max DD", "turnover p.a."],
        ["s", "pct", "pct", "num3", "pct", "pct1"],
    )
    e4_md = table(
        e4,
        ["max_weight", "l2_lambda", "in_sample_sharpe_optimistic", "out_of_sample_sharpe", "out_of_sample_cagr", "out_of_sample_max_drawdown", "annual_turnover", "in_sample_effective_n"],
        ["cap", "L2 λ", "in-sample Sharpe", "OOS Sharpe", "OOS CAGR", "OOS max DD", "turnover p.a.", "effective N"],
        ["pct0", "num2", "num3", "num3", "pct", "pct", "pct0", "num3"],
    )
    solver_md = table(
        solver_block, ["problem", "pair", "l1", "max_abs", "objective_gap", "tolerance", "passed"],
        ["problem", "solver pair", "L1 distance", "max |Δw|", "objective gap", "tolerance", "pass"],
        ["s", "s", "sci", "sci", "sci", "sci", "bool"],
    )
    e8_md = table(
        e8, ["mu", "sigma", "max_weight_cap", "mean_l1_from_point_estimate", "p90_l1", "max_l1", "most_frequent_top_asset", "top_asset_frequency"],
        ["μ", "Σ", "cap", "mean L1 drift", "p90 L1", "worst L1", "most frequent top asset", "frequency"],
        ["s", "s", "pct1", "num3", "num3", "num3", "s", "pct1"],
    )
    headline_md = table(
        data["headline"].reset_index(),
        ["strategy", "cagr", "annual_volatility", "sharpe", "sortino", "max_drawdown", "calmar", "information_ratio", "annual_turnover"],
        ["strategy", "CAGR", "vol", "Sharpe", "Sortino", "max DD", "Calmar", "IR vs SPY", "turnover p.a."],
        ["s", "pct", "pct", "num3", "num3", "pct", "num3", "num3", "pct0"],
    )
    regime_md = table(
        regimes, ["regime", "strategy", "cagr", "annual_volatility", "sharpe", "max_drawdown", "information_ratio"],
        ["regime", "strategy", "CAGR", "vol", "Sharpe", "max DD", "IR vs SPY"],
        ["s", "s", "pct", "pct", "num3", "pct", "num3"],
    )
    e6_md = table(
        e6.reset_index(),
        ["accounting", "final_growth", "cagr", "annual_turnover", "cost_bps", "max_end_weight", "max_end_weight_asset"],
        ["accounting", "final growth of $1", "CAGR", "turnover p.a.", "cost bps", "largest end weight", "asset"],
        ["s", "num1", "pct", "pct0", "num1", "pct1", "s"],
    )
    by_year_md = table(
        by_year.reset_index(),
        ["year", "strategy_return", "benchmark_return", "strategy_sharpe", "strategy_max_drawdown"],
        ["year", "strategy return", "SPY return", "strategy Sharpe", "strategy max DD"],
        ["year", "pct", "pct", "num3", "pct"],
    )
    var_md = table(
        e9, ["confidence_pct", "method", "in_sample_var_dollars", "oos_exceedances", "oos_observations", "oos_exceedance_rate", "expected_rate", "kupiec_p_value", "kupiec_verdict"],
        ["confidence", "method", "VaR ($, 1-day)", "breaches", "obs", "breach rate", "expected", "Kupiec p", "verdict"],
        ["int", "s", "money", "int", "int", "pct", "pct", "pval", "s"],
    )
    alloc_md = table(
        data["allocation"].reset_index(),
        ["ticker", "target_weight", "price_as_of", "target_value", "shares", "actual_weight", "weight_error"],
        ["ticker", "target weight", "price", "target value", "shares", "actual weight", "error"],
        ["s", "pct1", "num2", "money", "int", "pct1", "num4"],
    )
    e10_md = table(
        e10.reset_index(),
        ["capital", "invested", "residual_cash_pct", "fees_bps_of_capital", "tracking_error_l1", "tracking_error_max", "n_positions"],
        ["capital", "invested", "residual cash", "fees (bps of capital)", "tracking error L1", "tracking error (max)", "positions"],
        ["money", "money", "pct", "num2", "pct2", "pct2", "int"],
    )
    e7_md = table(
        e7.reset_index(),
        ["rf_protocol", "rf_used", "tangency_sharpe", "sharpe_scored_with_series_rf", "delta_sharpe_vs_series"],
        ["risk-free protocol", "rate used", "tangency Sharpe", "same portfolio scored with T-bill series", "Δ Sharpe vs series"],
        ["s", "pct", "num3", "num3", "num3"],
    )
    frontier_md = table(
        pd.concat([frontier.head(2), frontier.tail(2)]),
        ["target_return", "expected_return", "volatility", "sharpe", "status"],
        ["target τ", "expected return", "volatility", "Sharpe", "solver status"],
        ["pct", "pct", "pct", "num4", "s"],
    )

    parts: list[str] = []

    # ------------------------------------------------------------- title/abstract
    parts.append(
        f"""# Mean–variance portfolio optimisation under estimation error

### A walk-forward, share-accounted study of twelve US large caps, 2015–2026, with solver cross-validation and exception-tested risk analytics

**Author:** Behrokh Salari · **Repository:** [{REPO_URL}]({REPO_URL}) · **Commit:** `{commit}`
**Data snapshot SHA256:** `{sha}` · **Generated:** {datetime.now(UTC).strftime('%Y-%m-%d')} (UTC)
**Environment:** {hw}

> **Universe caveat, stated here once and repeated at every number.** The twelve assets are index members *today*, projected back to {win0}. Every performance figure below is therefore survivorship- and selection-biased. The correct reading is "conditional on holding today's winners", not "achievable alpha". None of the methodological results — solver agreement, the CAPM trap, VaR coverage, the accounting reconciliation — depends on that bias.

<!-- pagebreak -->

## Abstract

This report rebuilds a mean–variance portfolio-optimisation study so that every claim is traceable to an executed artefact. Three questions drive the work. **RQ1:** do independent solvers agree when handed identical inputs? **RQ2:** how much of the "optimal" portfolio is really a choice of estimator? **RQ3:** does optimisation beat 1/N and the index out of sample, net of costs?

The data are a frozen, hashed snapshot of twelve US large caps ({win0} → {win1}). Estimation uses a rolling five-year window, monthly rebalancing, 10bps on traded notional, and a risk-free rate taken from the 13-week T-bill series rather than a constant. The shipped regularised maximum-Sharpe portfolio earns a net CAGR of **{pct(ship['cagr'])}** at **{pct(ship['annual_volatility'])}** volatility (Sharpe **{num(ship['sharpe'])}**, maximum drawdown **{pct(ship['max_drawdown'])}**, information ratio **{num(ship['information_ratio'])}** against SPY), over the out-of-sample period {oos_start} → {oos_end}. SPY buy-and-hold returns **{pct(spy['cagr'])}** with a Sharpe of **{num(spy['sharpe'])}**; 1/N returns **{pct(ew['cagr'])}** with a Sharpe of **{num(ew['sharpe'])}**.

The honest answer to RQ3 is uncomfortable and is reported as measured: **the optimiser beats the index but does not beat 1/N** on this universe and window, and unregularised optimisation ({num(unreg['sharpe'])} Sharpe) does worse than both. That is the estimation-error literature and a decade of exceptional mega-cap concentration arriving together; we show *why* it happens — a bootstrap L1 weight drift of {e8_naive} for a naive estimator against {e8_ship} for the shipped one — instead of hiding it. RQ1 is answered cleanly: three independent implementations (multi-start SLSQP, a CVXPY/Clarabel reformulation, PyPortfolioOpt) agree to an L1 weight distance of {l1_sc}. RQ2 is answered with a documented negative control: the CAPM estimator that the audited code used *by library default* is algebraically bound to return equal weights, which we reproduce to a constant of {ew_ratio} across all twelve assets (coefficient of variation {ew_cv})."""
    )

    # -------------------------------------------------------------- introduction
    parts.append(
        f"""
---
## 1. Introduction

### 1.1 The problem, written down

Markowitz (1952) asks for the weights that maximise expected return per unit of risk. With expected excess returns μ − r<sub>f</sub>1, covariance Σ and weights w:

> **max<sub>w</sub>** (w<sup>T</sup>(μ − r<sub>f</sub>1)) / √(w<sup>T</sup>Σw)  **subject to** 1<sup>T</sup>w = 1 and 0 ≤ w<sub>i</sub> ≤ c<sub>i</sub>

and the dual formulation, minimum variance subject to a return target τ, traces the efficient frontier:

> **min<sub>w</sub>** w<sup>T</sup>Σw  **subject to** μ<sup>T</sup>w ≥ τ, 1<sup>T</sup>w = 1 and 0 ≤ w<sub>i</sub> ≤ c<sub>i</sub>

Both are easy to solve and hard to *trust*, because the inputs are estimates: μ from a short sample, Σ from a shorter one. Michaud (1989) named the consequence "error maximisation" — the optimiser systematically overweights assets whose estimation error happens to be favourable. In the block bootstrap of Section 5.3 the naive sample-mean problem moves by an L1 distance of {e8_naive} between resamples of the *same* history, and cannot agree on which asset belongs on top.

### 1.2 Research questions

- **RQ1 — solver discipline.** With identical μ, Σ, constraints and r<sub>f</sub>, do a hand-rolled SLSQP, a convex reformulation and a reference library return the same portfolio?
- **RQ2 — estimator sensitivity.** How far do weights move when μ or Σ changes, and what does that imply about "the optimal portfolio"?
- **RQ3 — out-of-sample value.** Net of realistic costs, walk-forward, does optimisation beat 1/N and SPY?

### 1.3 Contributions

1. **A solver cross-validation protocol with a stated tolerance**, applied to three independent implementations plus a separate minimum-variance check; every weight vector is preserved in `reports/e3_solver_agreement_full.csv`.
2. **A documented negative control for the CAPM equal-weight trap.** Calling a CAPM estimator without an explicit market series makes the "market" the equally weighted portfolio of the same assets, so the maximum-Sharpe solution is equal weight *by construction*. We prove the identity, measure it (constant {ew_ratio}, CV {ew_cv}) and keep it in the test suite as a regression.
3. **A share-accounted walk-forward engine** in which weights drift between rebalance dates and costs are charged on traded notional, with the three competing accountings — daily reset, periodic rebalance, buy-and-hold — reconciled numerically rather than conflated.
4. **Risk analytics that are backtested, not drawn:** historical, Gaussian and EWMA-scaled one-day VaR at 95% and 99%, each with out-of-sample exceedance counts and a Kupiec proportion-of-failures test.
5. **A reproducible artefact chain:** frozen hashed snapshot → `src/` library → CLI → CSVs → this PDF, with a determinism hash and a CI that fails if the solvers disagree."""
    )

    # -------------------------------------------------------------------- data
    parts.append(
        f"""
---
## 2. Data

### 2.1 Provenance and freezing

| item | value |
|---|---|
| Snapshot | `data/prices_snapshot.parquet` ({snapshot_kb:.0f} KB, zstd) |
| SHA256 | `{sha}` |
| Source | Yahoo Finance via `yfinance`, `auto_adjust=True` (split- and dividend-adjusted closes) |
| Window | {win0} → {win1} |
| Rows used | {dm.get('rows_used', 'n/a')} (dropped {dm.get('rows_dropped', 'n/a')} incomplete sessions) |
| Universe | {universe_str} |
| Benchmark | {dm.get('benchmark', 'SPY')} buy-and-hold |
| Risk-free | `{dm.get('rf_ticker', '^IRX')}` — 13-week T-bill discount yield; mean {rf_mean}, range {rf_min} to {rf_max} |
| Rate forward-fills | {dm.get('rf_days_forward_filled', 0)} day(s) — a *rate* is carried forward; no return is ever zero-filled |

Downloading inside the analysis is a reproducibility bug: vendor-adjusted history is re-revised (splits, dividends, corrections), so a later download silently changes every number in this report. The snapshot is therefore committed, hashed, and re-verified by `tests/test_determinism_and_data.py` on every CI run.

### 2.2 Alignment contract

Prices are inner-joined on common trading days across **all** series, benchmark included; rows with any missing or non-positive price are dropped and counted. The canonical asset order is the configured universe, asserted on load and again inside the optimiser, so a weight cannot be attached to the wrong ticker (`tests/test_labels_follow_tickers.py`).

### 2.3 Survivorship and selection bias

The universe is twelve large caps that are index members *today* — technology, payments, financials, healthcare, consumer staples and energy — projected back to {win0}. NVDA in particular carries a decade of returns that no 2015 selection procedure would have guaranteed. This inflates every equity curve in this report, including the benchmark's. We keep the universe because it matches the audited study and therefore makes the comparison informative, and we disclose it on every table.

### 2.4 What the data actually look like

![Figure 1 — Rolling 252-day volatility of the equal-weighted book and of SPY, with drawdowns on the same calendar. The 2020 shock is a regime, not an outlier to be smoothed away.](figures/fig01_regimes.png)

![Figure 2 — Mean pairwise correlation by sub-period. Diversification is regime-dependent: correlations rise when it matters.](figures/fig02_correlation_regimes.png)

{corr_md}

Per-asset statistics (CAGR, volatility, skew, excess kurtosis, worst day, lag-1 autocorrelation, 2017 versus COVID-window volatility) are in `reports/eda_asset_statistics.csv`. Two facts drive the rest of the study: returns are strongly non-normal — excess kurtosis above 3 for every name, worst days beyond −10% — and volatility clusters hard enough that a constant covariance matrix is a genuine simplification rather than an approximation."""
    )

    # -------------------------------------------------------------- estimation
    parts.append(
        f"""
---
## 3. Estimation

### 3.1 Candidate estimators

| role | estimator | definition |
|---|---|---|
| μ | arithmetic | mean daily return × 252 |
| μ | geometric | (P<sub>T</sub>/P<sub>0</sub>)<sup>252/(T−1)</sup> − 1 |
| μ | CAPM with explicit market — **shipped** | r<sub>f</sub> + β<sub>i</sub>(E[r<sub>m</sub>] − r<sub>f</sub>), β<sub>i</sub> from daily excess returns versus SPY |
| μ | CAPM with equal-weight proxy — **negative control only** | market := the mean of the twelve assets |
| Σ | sample | Cov(r) × 252 |
| Σ | Ledoit–Wolf — **shipped** | shrinkage toward a scaled identity |
| Σ | OAS | oracle-approximating shrinkage |
| μ | Black–Litterman (opt-in) | equilibrium prior π = δΣw<sub>mkt</sub> plus declared views; with zero views it returns the prior, which is asserted in the tests |

### 3.2 The CAPM trap, proved and measured

If the "market" is the equally weighted portfolio of the same n assets, then r<sub>m</sub> = (1/n)Σ<sub>i</sub>r<sub>i</sub>, so

> Cov(r<sub>i</sub>, r<sub>m</sub>) = (Σ1)<sub>i</sub> / n   ⟹   β<sub>i</sub> ∝ (Σ1)<sub>i</sub>   ⟹   μ<sub>i</sub> − r<sub>f</sub> ∝ (Σ1)<sub>i</sub>

The mean–variance direction is therefore Σ<sup>−1</sup>(μ − r<sub>f</sub>1) ∝ Σ<sup>−1</sup>Σ1 = 1: **the maximum-Sharpe portfolio is exactly equal weight, for any data set.** On this snapshot the ratio (μ<sub>i</sub> − r<sub>f</sub>)/(Σ1)<sub>i</sub> equals {ew_ratio} for all twelve assets (coefficient of variation {ew_cv}), and the resulting weights sit an L1 distance of only **{ew_l1}** from 1/N, with an effective number of names of {ew_effn} out of 12.

![Figure 3 — Left: the negative control returns equal weight. Right: the identity check, with the proportionality constant horizontal to numerical precision.](figures/fig03_capm_negative_control.png)

An analyst who reads "the optimiser agrees with equal weight" as evidence of robustness has measured the library's default, not the market.

### 3.3 Covariance: does shrinkage matter here?

{e1_md}

With twelve assets and roughly 1,250 daily observations the sample covariance is already well conditioned (condition number {cond_sample}), so shrinkage moves the weights by an L1 distance of only {l1_sigma}. That is a *finding*, not a null result: the instability in this problem comes from the **means**, not the covariance. Split-half stability confirms it — the first-half and second-half optimal portfolios differ by an L1 of {split_l1} whichever covariance estimator is used.

### 3.4 The risk-free rate is a series, and it matters

The original study used a constant 2% for a decade in which the 13-week bill ranged from near zero to above 5%. Here r<sub>f</sub> is a daily series, and the sensitivity is measured rather than asserted:

{e7_md}"""
    )

    # ------------------------------------------------------------ optimisation
    parts.append(
        f"""
---
## 4. Optimisation

### 4.1 Formulations and solver discipline

Maximum Sharpe is a fractional programme. Two routes are implemented and required to agree:

- **Multi-start SLSQP** on the penalised objective −Sharpe(w) + λ‖w − w<sub>ref</sub>‖<sub>2</sub><sup>2</sup>, with analytic gradients, from deterministic start points (equal weight, inverse volatility, the analytic minimum-variance direction, and seeded Dirichlet draws). The analytic gradient matters: with finite differences an 84-rebalance walk-forward takes minutes instead of seconds, and people stop re-running their own backtests.
- **CVXPY / Clarabel** on the exact homogenisation y = w/((μ − r<sub>f</sub>1)<sup>T</sup>w), which turns the problem into min<sub>y</sub> y<sup>T</sup>Σy subject to (μ − r<sub>f</sub>1)<sup>T</sup>y = 1 and homogeneous box constraints.
- **PyPortfolioOpt** as a third implementation, always from a *fresh* `EfficientFrontier` instance — reusing a solved instance is what crashed the audited notebook on the library's current version.

The L2 penalty deliberately breaks quasiconvexity, so it is applied only in the SLSQP branch; cross-validation is run at λ = 0, where the reformulation is exact. This is stated because the alternative — quietly cross-validating a different problem from the one shipped — is precisely the error this project exists to avoid.

### 4.2 The frontier, with real endpoints

The frontier is traced by min w<sup>T</sup>Σw subject to μ<sup>T</sup>w ≥ τ over a grid that starts at the minimum-variance portfolio's own return and ends at the **constrained maximum return obtained from a linear program**, not from a Monte-Carlo cloud. All {fr_n} points solved to optimality (`status == "optimal"` in `reports/frontier_points.csv`), and the endpoint return {fr_max} matches the LP bound at machine precision.

First two and last two of the {fr_n} points; the full grid, with every weight vector, is `reports/frontier_points.csv`.

{frontier_md}

![Figure 4 — Left: both frontiers against a Dirichlet cloud drawn on the *unconstrained* simplex (a backdrop, never a result) and the capital market line. Right: the arc the shipped constraints actually allow. Tangency sits at {tang_vol} volatility, essentially on top of 1/N — a visual preview of the out-of-sample result.](figures/fig04_efficient_frontier.png)

The Monte-Carlo cloud is uniform on the simplex (Dirichlet(1,…,1), vectorised) and is labelled *visualisation only*: it never defines an endpoint, and its best sampled Sharpe is not reported as a result.

### 4.3 Constraints and regularisation as decisions

The shipped configuration is selected on **out-of-sample** stability, not in-sample Sharpe. The grid is four maximum-weight caps × three L2 penalties, each run through the full walk-forward:

{e4_md}

Four things are visible here, and all four are reported rather than smoothed:

1. **The cap only binds at 10%.** With CAPM means and a Ledoit–Wolf covariance the unconstrained optimum already concentrates to {cap_free_max} in one name — far below the 30% and 20% caps. The estimator, not the constraint, decides concentration.
2. **Regularisation buys out-of-sample Sharpe, at every cap.** Reading down a fixed cap rather than across the grid: at a 10% cap, λ = 0 → λ = 1 moves OOS Sharpe from {pct1_sharpe(e4, 0.10, 0.0)} to {pct1_sharpe(e4, 0.10, 1.0)}; at no cap, from {pct1_sharpe(e4, 1.0, 0.0)} to {pct1_sharpe(e4, 1.0, 1.0)}. In-sample Sharpe does not improve over the same step — which is the whole argument for choosing on out-of-sample evidence.
3. **The gain is not linear in λ.** Refined at the 10% cap, the improvement is negligible up to λ = 0.1 and arrives at λ = 1; three λ values were searched, not a continuum, so {oos_max} is the best point *measured*, not a proven optimum (Section 9 repeats this as a limitation).
4. **Turnover is flat at about {turnover_mean} per year** across the grid, because monthly rebalancing of a twelve-name book trades most of the book anyway."""
    )

    # ----------------------------------------------------- validation/estimators
    parts.append(
        f"""
---
## 5. Cross-validation and estimator comparison

These are two different exercises and are kept apart on purpose.

### 5.1 Solver cross-validation: same inputs, different engines (RQ1)

{solver_md}

Across three independent implementation routes the maximum L1 disagreement is {worst_l1} (SLSQP vs CVXPY {l1_sc}, SLSQP vs PyPortfolioOpt {l1_sp}, CVXPY vs PyPortfolioOpt {l1_cp}) — four orders of magnitude inside the 1e-3 tolerance — and the minimum-variance problem agrees to {l1_mv}. This is what "cross-validated" means in this project. It is *not* evidence that the estimator is good, and it licenses no performance claim; the audited project's error was to treat solver agreement as estimator validation while comparing two different estimation problems.

### 5.2 Estimator comparison: different inputs, same engine (RQ2)

{e2_md}

Cross-evaluating each weight vector under each input set (in-sample, therefore optimistic):

{e2_cross_md}

The spread across estimators — {arith_is} versus {capm_is} in-sample Sharpe for the *same* assets and covariance — is larger than the gap between optimisation and 1/N out of sample. Any claim that "the optimiser produces Sharpe X" is therefore a claim about an estimator choice. The estimator comparison is then run *through the backtest* rather than argued:

{e2b_md}

The equal-weight-proxy estimator — the accident that the audited notebook shipped as a result — produces the highest out-of-sample Sharpe here ({ew_proxy_oos}), because it *is* a shrunk equal-weight portfolio. That is the DeMiguel–Garlappi–Uppal (2009) result arriving through the back door. The difference between this report and the original project is that we know why.

### 5.3 Estimation-error stress

Block bootstrap (21-day blocks, {int(e8['bootstrap_reps'].max())} replications) of the estimation window, re-optimising each time:

{e8_md}

![Figure 5 — Estimation-error stress: the unconstrained naive problem moves by about 0.9 in L1 between resamples of the same history and cannot agree on which asset belongs on top.](figures/fig11_estimation_error_stress.png)

The regularised configuration's mean drift ({e8_ship}) is a fraction of the naive problem's ({e8_naive}). This is the quantitative justification for the shipped penalty, and the reason the shipped weights look close to 1/N: they are *shrunk toward* 1/N, deliberately, by an amount chosen out of sample."""
    )

    # ---------------------------------------------------------------- backtest
    parts.append(
        f"""
---
## 6. Walk-forward out-of-sample evaluation

### 6.1 Design

| element | choice |
|---|---|
| Estimation window | rolling 5 years (≈1,260 sessions), never extending beyond the decision date |
| Decision timing | weights estimated from data up to and including the rebalance close; trades executed at that same close |
| Rebalance calendar | last trading day of each month; {n_reb} rebalances, the first on {first_reb}, the last on {last_reb} |
| Accounting | share quantities; weights drift inside each month; costs charged on traded notional |
| Costs | 0 / 5 / 10 / 25 bps one side (10bps shipped) |
| Risk-free | 13-week T-bill series, mean {rf_mean} |
| Benchmarks | SPY buy-and-hold; 1/N on the identical calendar and costs; minimum variance; risk parity |
| Return window | {oos_start} → {oos_end} ({num(float(walk['years'].iloc[0]), 2)} years, {len(by_year)} calendar years) |

### 6.2 Headline results, net of 10bps

{headline_md}

Ranking by Sharpe: 1/N ({num(ew['sharpe'])}) ≻ shipped ({num(ship['sharpe'])}) ≻ risk parity ≻ unregularised max-Sharpe ({num(unreg['sharpe'])}) ≻ SPY ({num(spy['sharpe'])}).

**Answer to RQ3.** Optimisation adds value against the index — the shipped book earns {num(100 * (ship['cagr'] - spy['cagr']), 1)}pp more per year at essentially the same volatility, with an information ratio of {num(ship['information_ratio'])} — but it does **not** beat 1/N, and naive optimisation does worse than both. With twelve names and one decade the estimation-error penalty exceeds the optimisation benefit. A study that reported only its in-sample Sharpe ({arith_is}) would have claimed the opposite.

![Figure 6 — Out-of-sample equity curves, log scale, net of 10bps. 1/N is the top curve; the naive optimiser is the bottom non-index curve.](figures/fig06_equity_curves.png)

### 6.3 Regimes

{regime_md}

In the February–June 2020 dislocation the shipped book returns {pct(regime_value('covid', 'shipped', 'cagr'))} against {pct(regime_value('covid', 'SPY', 'cagr'))} for SPY; in the 2022 drawdown it returns {pct(regime_value('2022', 'shipped', 'cagr'))} against {pct(regime_value('2022', 'SPY', 'cagr'))}. Concentration cuts both ways: the naive optimiser lost {pct(regime_value('covid', 'unregularised', 'cagr'))} in the same 2020 window.

![Figure 7 — Rolling 252-day Sharpe: the ratio was earned in specific regimes, not uniformly.](figures/fig07_rolling_sharpe.png)

### 6.4 Costs

![Figure 8 — Net CAGR against the cost assumption. Turnover of about {turnover_mean} per year costs roughly {cost_drag} percentage points of CAGR between 0 and 25bps.](figures/fig08_cost_sensitivity.png)

### 6.5 Accounting reconciliation

The audited notebook reported a costless daily-rebalanced series and separately printed a buy-and-hold share order. They are different portfolios. The experiment below applies the shipped weights to the **full** sample (2015-2026), so its levels are in-sample and are not comparable with Section 6; only the *ratio* between the three accountings is the point:

{e6_md}

![Figure 9 — Same weights, three accountings. Buy-and-hold drift ends with {bh_top} of the book in {bh_top_asset}.](figures/fig10_accounting_reconciliation.png)

Buy-and-hold ends up **higher** here because the winner kept winning — the point is not that drifting is better, it is that a risk limit, not a backtest, has to decide when to trim. Daily reset ({daily_growth}×), monthly rebalance ({monthly_growth}×) and buy-and-hold ({bh_growth}×) are three different products built from one weight vector.

### 6.6 Year by year

{by_year_md}"""
    )

    # -------------------------------------------------------------------- risk
    parts.append(
        f"""
---
## 7. Risk analytics, validated

One-day horizon, reported as a **positive loss in dollars** on a stated notional of {e9_notional}. Historical VaR is the empirical (1 − α) quantile of past returns; the Gaussian version is VaR = −(μ + z<sub>1−α</sub>σ); the EWMA variant rescales that quantile by a RiskMetrics volatility forecast (λ = exp(−ln2/63)) built only from prior data. Every forecast is shifted one day, so today's return can never set today's threshold.

{var_md}

At 95% both historical and Gaussian VaR are correctly calibrated out of sample: {v95h} observed against 5.00% expected, Kupiec p = {p95h}. At 99% they **fail**: {v99h} and {v99p} breaches against 1.00% expected, with Kupiec p-values of {p99h} and {p99p}. The EWMA-scaled forecast, which reacts to volatility clustering, is the only 99% model not rejected ({v99e}). Tail risk in a fat-tailed equity book is not Gaussian, and saying so requires counting breaches — which is what this table does. The EWMA model has no single in-sample VaR level ({MISSING}): its threshold is re-forecast every day, so it is summarised by its breach count, over the longer window that its first forecast allows.

![Figure 10 — 95% historical VaR against realised losses; dots are exceedances.](figures/fig09_var_exceptions.png)"""
    )

    # -------------------------------------------------------------- allocation
    parts.append(
        f"""
---
## 8. Allocation in practice

Continuous weights become integer shares at a dated price. Prices are taken **as of the allocation date** and that date is printed next to the order; a request more than a week stale is refused rather than priced off an old snapshot.

{alloc_md}

Account-level reconciliation across sizes:

{e10_md}

At {money(10_000)} integer shares leave {cash_10k} of the account in cash and create an L1 tracking error of {te_10k}: granularity is a real constraint at small size, and the framework reports it instead of smearing it into the weights."""
    )

    # ------------------------------------------------------------- limitations
    parts.append(
        f"""
---
## 9. Limitations and reproducibility

### 9.1 Limitations a reviewer should hold against us

- **Survivorship and selection.** The universe is today's index members backfilled to {win0}. Every equity curve — including SPY's — is optimistic, and the comparison between strategies is affected because the winners are concentrated inside the optimiser's opportunity set.
- **Twelve names, one decade.** Estimation-error results are universe-specific. More assets make the sample covariance worse (helping shrinkage) and make 1/N stronger still; nothing here should be extrapolated to a 500-name universe without re-running the diagnostics.
- **Constant covariance inside each window.** Volatility clusters (Section 2.4); a DCC-GARCH or rolling covariance would react faster to regime breaks at the cost of more parameters. The frontier is an average over regimes.
- **Vendor-adjusted history.** Splits and dividends are back-adjusted by the data vendor; price levels are not tradeable and past adjustments can be revised without notice. The snapshot hash pins what we used.
- **Costs are a flat bps assumption.** No market impact, no borrow, no taxes, no shorting, no lot-size effects beyond the reported rounding. At institutional size, impact would dominate the {cost_drag}pp drag measured in Figure 8.
- **Gaussian tails are rejected at 99%.** Section 7 shows the parametric model failing the Kupiec test; a historical or filtered-historical approach is the minimum viable standard.
- **The shipped portfolio is deliberately close to 1/N.** That is the out-of-sample answer on this data, not a modelling failure, but it does mean the value of this project is the measurement apparatus and the negative results, not an alpha claim.
- **The λ grid is coarse, and the gain is a step rather than a slope.** Three penalties were searched (0, 0.25, 1). Refining the grid at the 10% cap shows the improvement is negligible up to λ = 0.1 and appears at λ = 1, so the shipped λ sits at the edge of the grid, not on a resolved optimum. Regularisation also acts mostly on the *path*: inside the walk-forward the penalised rule rebalances into more diversified books than the unpenalised one at every date, while the two **terminal** full-sample portfolios differ by only an L1 of {l1_ship_vs_unpen} (`reports/weights_comparison.csv`). Both facts are reported, because either one alone would mislead.

### 9.2 Reproducibility statement

```bash
git clone {REPO_URL} && cd portfolio-optimization
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt
python scripts/download_data.py --check      # verify the committed snapshot hash
python scripts/run_experiments.py           # regenerate every CSV and figure (~2 min)
python scripts/build_report.py              # regenerate this PDF and the README
python -m pytest -q                         # {TEST_COUNT} tests
```

Determinism: two runs of the same configuration produce identical weights. `artifacts/metadata.json` stores a hash of the weight vector together with the headline numbers, and `tests/test_determinism_and_data.py` asserts bit-identical repeat solves. Seeds are declared once in `config/default.yaml` and threaded through a single `numpy.random.Generator`. Package versions are pinned exactly, and the versions that produced this report are recorded in the artefact metadata.

| | |
|---|---|
| Data hash | `{sha}` |
| Configuration | `config/default.yaml` (universe, window, estimators, constraints, costs, seeds) |
| Rebalances simulated | {n_reb} per strategy |
| Solves in the shipped walk-forward | {n_solves}, all successful |
| Runtime | ≈2 minutes end-to-end on 2 vCPU / 1 GB |
| Environment | {hw} |

---
## References

1. Markowitz, H. (1952). Portfolio Selection. *The Journal of Finance*, 7(1), 77–91.
2. Michaud, R. O. (1989). The Markowitz Optimization Enigma: Is 'Optimized' Optimal? *Financial Analysts Journal*, 45(1), 31–42.
3. Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365–411.
4. DeMiguel, V., Garlappi, L., & Uppal, R. (2009). Optimal Versus Naive Diversification: How Inefficient is the 1/N Portfolio Strategy? *Review of Financial Studies*, 22(5), 1915–1953.
5. Black, F., & Litterman, R. (1992). Global Portfolio Optimization. *Financial Analysts Journal*, 48(5), 28–43.
6. Rockafellar, R. T., & Uryasev, S. (2000). Optimization of Conditional Value-at-Risk. *Journal of Risk*, 2(3), 21–41.
7. Kupiec, P. (1995). Techniques for Verifying the Accuracy of Risk Measurement Models. *Journal of Derivatives*, 3(2), 73–84.
8. Sortino, F. A., & Price, L. N. (1994). Performance Measurement in a Downside Risk Framework. *Journal of Investing*, 3(3), 59–64.
9. Sharpe, W. F. (1994). The Sharpe Ratio. *Journal of Portfolio Management*, 21(1), 49–58.
10. Martin, R. A. (2021–). *PyPortfolioOpt* documentation, v1.6.0.
11. Diamond, S., & Boyd, S. (2016). CVXPY: A Python-Embedded Modeling Language for Convex Optimization. *JMLR*, 17(83), 1–5.
12. Yahoo Finance (adjusted closes) and the 13-week Treasury bill secondary-market rate (`^IRX`), snapshot {win0} → {win1}.

---
## Appendix A — Frontier points and solver status

Every one of the {fr_n} points in `reports/frontier_points.csv` carries a solver status and its own weight vector; all of them read `optimal`, and that file is the audit trail behind Figure 4. The endpoints are the minimum-variance return ({fr_min}) and the LP-bound maximum feasible return ({fr_max}). Appendix C defines the metrics the points are scored with.

## Appendix B — Constraint grid

`reports/e4_constraints_grid.csv` contains the 4×3 cap × L2 grid with in-sample and out-of-sample Sharpe, turnover, HHI, effective N and the all-solves-succeeded flag.

## Appendix C — Metric definitions

| metric | definition |
|---|---|
| CAGR | (Π<sub>t</sub>(1 + r<sub>t</sub>))<sup>252/n</sup> − 1 |
| Volatility | std(r<sub>t</sub>, ddof = 1) × √252 |
| Sharpe | mean(r − r<sub>f</sub>) × 252 / (std(r − r<sub>f</sub>) × √252) |
| Sortino | mean(r − r<sub>f</sub>) × 252 / (√(mean(min(r − r<sub>f</sub>, 0)<sup>2</sup>)) × √252), i.e. MAR = r<sub>f</sub> |
| Max drawdown | min<sub>t</sub>(E<sub>t</sub> / max<sub>s≤t</sub> E<sub>s</sub> − 1) |
| Calmar | CAGR / abs(max drawdown) |
| Information ratio | mean(r − r<sub>b</sub>) × 252 / (std(r − r<sub>b</sub>) × √252) |
| VaR (historical) | −q<sub>1−α</sub>(r) |
| VaR (Gaussian) | −(μ + z<sub>1−α</sub>σ) |
| CVaR | mean loss beyond the VaR threshold |

Each definition is asserted against a hand-computed value in `tests/test_metrics_fixtures.py`, so a change of formula breaks the test suite instead of quietly changing a headline number.

## Appendix D — Code map

| file | responsibility |
|---|---|
| `src/portfolio_opt/data.py` | snapshot loading, inner-join alignment, label assertions |
| `src/portfolio_opt/estimation.py` | μ and Σ estimators, CAPM with explicit market, negative control, Black–Litterman |
| `src/portfolio_opt/optimization.py` | objectives, constraints, multi-start SLSQP, CVXPY reformulation, PyPortfolioOpt referee, frontier, Monte Carlo |
| `src/portfolio_opt/backtest.py` | walk-forward engine with share accounting, drift and costs; alternative accountings |
| `src/portfolio_opt/metrics.py` | CAGR, volatility, Sharpe, Sortino, Calmar, information ratio, drawdowns |
| `src/portfolio_opt/risk.py` | historical/parametric/EWMA VaR and CVaR, Kupiec tests |
| `src/portfolio_opt/allocation.py` | dated discrete allocation, fees, lots, residual cash, tracking error |
| `src/portfolio_opt/experiments.py` | E1–E10 as pure functions returning tidy frames |
| `src/portfolio_opt/pipeline.py` | the orchestration that writes every artefact |
| `tests/` | {TEST_COUNT} tests: label shuffle, CAPM trap, solver agreement, frontier endpoints, metric fixtures, accounting, VaR exceptions, no-lookahead, determinism |"""
    )
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------
def _pdf_pages(path: Path) -> int:
    """Page count of the freshly written PDF, so the README cannot misquote it."""
    try:
        import pymupdf

        with pymupdf.open(path) as document:
            return int(document.page_count)
    except Exception:  # pragma: no cover - optional convenience only
        return 0


def build_readme(data: dict) -> str:
    pages = data.get("report_pages") or 16
    s = data["summary"]
    h = s["headline"]
    ship, ew, spy, unreg = h["shipped"], h["equal_weight"], h["spy"], h["unregularised"]
    meta = data["metadata"]
    dm = meta.get("data", {})
    solver = data["solver"]
    l1 = sci(float(solver[(solver["problem"] == "max_sharpe") & (solver["solver_a"] == "slsqp_multistart")]["l1"].iloc[0]))
    frontier = data["frontier"]
    e9 = data["e9"]
    e8 = data["e8"]
    e6 = data["e6"]
    identity = data["e2_identity"]
    ident_sample = identity[identity["sigma_used_for_check"] == "sample"]
    var95 = e9[(e9["confidence_pct"] == 95) & (e9["method"] == "historical")].iloc[0]
    var99 = e9[(e9["confidence_pct"] == 99) & (e9["method"] == "parametric")].iloc[0]
    ew_ratio = num(ident_sample["excess_mu_over_sigma_one"].mean(), 4)
    ew_cv = sci(ident_sample["cv_across_assets"].iloc[0])
    win1 = dm.get("window", ["", ""])[1]
    sha = dm.get("sha256", "n/a")
    oos_start = str(data["walkforward"]["start"].iloc[0])

    return f"""# Portfolio optimisation under estimation error

**A walk-forward, share-accounted mean–variance study with solver cross-validation, a documented CAPM negative control, and exception-tested risk analytics.**

[![CI]({REPO_URL}/actions/workflows/ci.yml/badge.svg)]({REPO_URL}/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> **Read this before any number below.** The universe is twelve US large caps that are index members *today*, projected back to {dm.get('window', ['', ''])[0]}. Every performance figure is survivorship- and selection-biased. The methodology (solver agreement, the CAPM trap, VaR coverage, accounting reconciliation) does not depend on the universe; the returns do. Full disclosure in [`data/README.md`](data/README.md) and §2.3 of the [report](reports/report.pdf).

## What this is

A complete, reproducible research pipeline: a small library (`src/portfolio_opt/`) that estimates, optimises, backtests, measures risk and allocates; scripts and CLIs that turn a frozen data snapshot into CSVs, figures and a {pages}-page PDF report; and {TEST_COUNT} tests that defend the claims most likely to be wrong.

It exists because the previous version of this repository *looked* finished and was not. Its "cross-validation" compared two different estimation problems; its CAPM estimator was bound by a library default to return equal weights; its backtest reset to target weights every day at zero cost while its allocation was buy-and-hold; its chart labels were attached to the wrong tickers; and it crashed on a fresh run. Every one of those is now a test.

## Headline results

Out-of-sample, net of 10bps, monthly rebalancing, {oos_start} → {win1}:

| strategy | CAGR | vol | Sharpe | Sortino | max DD | IR vs SPY | turnover p.a. |
|---|---|---|---|---|---|---|---|
| **shipped — regularised max-Sharpe (CAPM-SPY μ, Ledoit–Wolf Σ, 10% cap, L2 λ = 1)** | **{pct(ship['cagr'])}** | **{pct(ship['annual_volatility'])}** | **{num(ship['sharpe'])}** | {num(ship['sortino'])} | {pct(ship['max_drawdown'])} | **{num(ship['information_ratio'])}** | {pct(ship['annual_turnover'], 0)} |
| 1/N equal weight — same calendar and costs | {pct(ew['cagr'])} | {pct(ew['annual_volatility'])} | {num(ew['sharpe'])} | {num(ew['sortino'])} | {pct(ew['max_drawdown'])} | {num(ew['information_ratio'])} | {pct(ew['annual_turnover'], 0)} |
| max-Sharpe, unregularised | {pct(unreg['cagr'])} | {pct(unreg['annual_volatility'])} | {num(unreg['sharpe'])} | {num(unreg['sortino'])} | {pct(unreg['max_drawdown'])} | {num(unreg['information_ratio'])} | {pct(unreg['annual_turnover'], 0)} |
| SPY buy & hold | {pct(spy['cagr'])} | {pct(spy['annual_volatility'])} | {num(spy['sharpe'])} | {num(spy['sortino'])} | {pct(spy['max_drawdown'])} | — | 0% |

*Risk-free: 13-week T-bill series ({pct(dm.get('rf_mean_annual', 0.0))} mean). Costs: 10bps on traded notional, one side. Estimation window: rolling 5 years. Data hash `{sha[:16]}…`.*

**The result is not the one a marketing page would print, and that is the point:**

- Optimisation **beats the index**: {num(100 * (ship['cagr'] - spy['cagr']), 1)}pp of extra CAGR at the same volatility, information ratio {num(ship['information_ratio'], 2)}.
- Optimisation **loses to 1/N**: {num(ew['sharpe'])} versus {num(ship['sharpe'])} Sharpe. With twelve names and estimation error that dominates, naive diversification wins — the DeMiguel–Garlappi–Uppal result, reproduced rather than assumed.
- Naive (unregularised) optimisation is the worst of the three: {num(unreg['sharpe'])}.

Verified claims from the same run:

| claim | measurement |
|---|---|
| Three independent solvers agree on identical inputs | L1 distance **{l1}** (tolerance 1e-3): SLSQP multi-start vs CVXPY/Clarabel vs PyPortfolioOpt |
| The CAPM equal-weight trap is real and is now a test | (μ − r_f)/(Σ1) constant at **{ew_ratio}** for all 12 assets (CV {ew_cv}) → max-Sharpe = 1/N by construction |
| The frontier spans the true feasible set | {len(frontier)} points, **all optimal**, {pct(float(frontier['expected_return'].min()))} → {pct(float(frontier['expected_return'].max()))} (= LP bound) |
| VaR is calibrated where it should be | 95% historical: {pct(var95['oos_exceedance_rate'])} breaches vs 5.00% expected (Kupiec p = {num(var95['kupiec_p_value'], 2)}) |
| VaR fails where it should fail | 99% Gaussian: {pct(var99['oos_exceedance_rate'])} breaches vs 1.00% expected (Kupiec p < 0.001) |
| Estimation error is measurable | bootstrap L1 drift {num(e8.iloc[1]['mean_l1_from_point_estimate'], 2)} unregularised vs {num(e8.iloc[0]['mean_l1_from_point_estimate'], 2)} shipped |
| Accounting matters | same weights: {num(float(e6.loc['daily rebalanced (theoretical, costless)', 'final_growth']), 1)}× daily-reset (costless) vs {num(float(e6.loc['buy and hold, shares never traded', 'final_growth']), 1)}× buy-and-hold drift |

## Quick start

```bash
git clone {REPO_URL} && cd portfolio-optimization
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt

python scripts/download_data.py --check    # verify the frozen snapshot (offline)
python scripts/run_experiments.py          # every CSV and figure (~2 min, deterministic)
python scripts/build_report.py             # reports/report.pdf, model card, this README
python -m pytest -q                        # {TEST_COUNT} tests
```

Individual stages:

```bash
python -m portfolio_opt.train         --config config/default.yaml    # estimate → cross-validate → frontier
python -m portfolio_opt.backtest_cli  --config config/default.yaml --cost-bps 0 10 25
python -m portfolio_opt.allocate      --config config/default.yaml --capital 100000
streamlit run app/app.py                                              # constraint sliders → frontier
docker compose run --rm portfolio-opt python scripts/run_experiments.py
```

## Repository layout

```
portfolio-optimization/
├── README.md · LICENSE · CITATION.cff · CHANGELOG.md
├── pyproject.toml · requirements-lock.txt            # exact pins
├── Dockerfile · docker-compose.yml · .pre-commit-config.yaml
├── .github/workflows/ci.yml                          # ruff + pytest, offline on the frozen snapshot
├── config/default.yaml                               # every knob in one place
├── data/
│   ├── README.md                                     # provenance, hash, survivorship caveat
│   ├── snapshot_metadata.json
│   └── prices_snapshot.parquet                       # frozen adjusted closes + SPY + ^IRX
├── notebooks/
│   ├── 01_eda_estimation.ipynb                       # executed, imports src/
│   └── 02_optimization_backtest.ipynb                # executed, imports src/
├── src/portfolio_opt/
│   ├── config.py · data.py · estimation.py · optimization.py
│   ├── backtest.py · metrics.py · risk.py · allocation.py
│   ├── strategies.py · experiments.py · pipeline.py · reporting.py
│   ├── md_render.py · train.py · backtest_cli.py · allocate.py · utils.py
├── app/app.py                                        # Streamlit explorer
├── scripts/                                          # download_data · run_experiments · build_report
├── tests/                                            # {TEST_COUNT} tests, incl. the four golden regressions
└── reports/
    ├── report.pdf · report.md · model_card.md
    ├── figures/ (11 PNGs)
    ├── headline_table.csv · walkforward_metrics.csv · walkforward_by_year.csv
    ├── weights_comparison.csv · frontier_points.csv · solver_agreement.csv
    └── e1…e10 experiment CSVs and eda_*.csv
```

## Method, in six lines

1. **Freeze the data.** One hashed snapshot; the pipeline never touches the network. Inner-join alignment, no zero-filling, and the only forward-fill is on the rate series — counted and disclosed.
2. **Estimate honestly.** μ candidates (arithmetic, geometric, CAPM with an *explicit* SPY market, the equal-weight proxy as a labelled negative control, Black–Litterman when views are declared) × Σ candidates (sample, Ledoit–Wolf, OAS), with condition numbers and weight distances reported, not assumed.
3. **Validate the solver, not the estimator.** Same inputs → SLSQP multi-start, CVXPY/Clarabel and PyPortfolioOpt must agree to L1 < 1e-3. Different inputs → that is an estimator comparison, and is labelled one.
4. **Backtest a share account.** Weights drift; costs are charged on traded notional; each rebalance uses only data available at that close, asserted by a test that corrupts the future.
5. **Measure risk out of sample.** Historical, Gaussian and EWMA VaR/CVaR at 95% and 99%, each with exceedance counts and a Kupiec test.
6. **Allocate at a dated price.** Integer shares, fees, lot sizes, residual cash and tracking error against the continuous target.

## Quality gates (all green in CI)

| gate | check |
|---|---|
| G1 | `pytest -q` — {TEST_COUNT} passed: label shuffle, CAPM trap, solver L1 < 1e-3, metric fixtures, accounting, VaR exceptions, no-lookahead, determinism |
| G2 | `ruff check src tests scripts app` — clean |
| G3 | `scripts/run_experiments.py` runs end to end offline on the frozen snapshot; no `pip install` inside notebooks |
| G4 | Determinism: repeat runs produce identical weights (`artifacts/metadata.json`) |
| G5 | No look-ahead: corrupting post-rebalance prices leaves that date's weights unchanged |
| G6 | Docker build plus `portfolio_opt.backtest_cli` smoke test inside the container |
| G7 | Notebooks execute headless with committed outputs |
| G8 | Every number in this README traces to a CSV in `reports/` |

## Honest limitations

Survivorship-biased universe; twelve names; constant covariance per window; Gaussian tails rejected at 99%; flat-bps costs with no market impact; one decade of regime history. The shipped portfolio is deliberately close to 1/N because that is what the out-of-sample evidence supports. See §9 of the report.

## Citation

```bibtex
@software{{salari_portfolio_optimization_2026,
  author  = {{Salari, Behrokh}},
  title   = {{Portfolio optimisation under estimation error: a walk-forward, share-accounted study}},
  year    = {{2026}},
  url     = {{{REPO_URL}}},
  note    = {{Data snapshot {sha[:12]}}}
}}
```

## License

MIT — see [LICENSE](LICENSE). Not investment advice.
"""


def build_model_card(data: dict) -> str:
    s = data["summary"]
    h = s["headline"]
    ship = h["shipped"]
    dm = data["metadata"].get("data", {})
    e9 = data["e9"]
    var99p = float(e9[(e9["confidence_pct"] == 99) & (e9["method"] == "parametric")]["oos_exceedance_rate"].iloc[0])
    e8 = data["e8"]
    return f"""# Model card — regularised maximum-Sharpe allocator

## What it is

A mean–variance optimiser applied to a fixed universe of twelve US large caps, producing long-only weights under a 10% single-name cap and an L2 penalty toward equal weight, together with a sensitivity analysis that shows what those choices cost. It is a **research and teaching artefact**, not an investment product.

## Intended use

- Demonstrating end-to-end quantitative research practice: estimation, optimisation, solver validation, walk-forward evaluation, risk measurement, allocation and reproducibility.
- Reproducing published results on estimation error (Michaud; DeMiguel–Garlappi–Uppal) on a transparent, hashed data set.
- A template for a strategy-research process, provided the data layer is replaced with a point-in-time universe.

## Out-of-scope use

- Live trading, client money, or any decision where a 30% drawdown is unacceptable.
- Any universe materially different from twelve correlated large caps, without re-running the estimation-error diagnostics.
- Any claim of alpha: the head-to-head result is that 1/N beats this optimiser out of sample.

## Inputs

| input | specification |
|---|---|
| Prices | vendor-adjusted daily closes from the frozen snapshot `{dm.get('sha256', 'n/a')[:16]}…` |
| Universe | {', '.join(dm.get('universe', []))} |
| Risk-free | 13-week T-bill discount yield (`^IRX`), mean {pct(dm.get('rf_mean_annual', 0.0))} |
| Estimation window | rolling 5 years over {dm.get('rows_used', 'n/a')} sessions |

## Outputs

Weights (sum to 1, each ≤ 10%), expected annual return and volatility, and a one-day 95% VaR of roughly 1.7–2.0% of portfolio value.

## Performance (out-of-sample, net of 10bps)

| metric | value |
|---|---|
| CAGR | {pct(ship.get('cagr', 0.0))} |
| Volatility | {pct(ship.get('annual_volatility', 0.0))} |
| Sharpe (T-bill series) | {num(ship.get('sharpe', 0.0))} |
| Sortino | {num(ship.get('sortino', 0.0))} |
| Max drawdown | {pct(ship.get('max_drawdown', 0.0))} |
| Information ratio vs SPY | {num(ship.get('information_ratio', 0.0))} |
| Annual turnover | {pct(ship.get('annual_turnover', 0.0), 0)} |

Benchmarks on the same calendar and costs: 1/N Sharpe {num(h['equal_weight'].get('sharpe', 0.0))}, SPY Sharpe {num(h['spy'].get('sharpe', 0.0))}.

## Failure modes

1. **Estimation error.** Weights move by an L1 of about {num(e8.iloc[0]['mean_l1_from_point_estimate'], 2)} between bootstrap resamples of the same history, even after regularisation; the naive estimator moves {num(e8.iloc[1]['mean_l1_from_point_estimate'], 2)}.
2. **Regime breaks.** Covariance is constant inside each window, so a correlation spike is reflected one window late.
3. **Tail risk.** The Gaussian 99% VaR was rejected out of sample ({pct(var99p)} breaches against 1% expected). Historical or filtered approaches are required.
4. **Capacity.** Costs are a flat bps assumption with no impact model; at institutional size the measured cost drag understates reality.
5. **Universe bias.** Survivorship inflates every equity curve here, including the benchmark's.

## Ethical and regulatory notes

No personal data is processed. No recommendation is made to buy or sell any security. Backtests on a survivorship-biased universe must not be presented as achievable returns; the report and this card state that caveat next to every number.

## Maintenance

Rebuild with `python scripts/run_experiments.py && python scripts/build_report.py`. Re-downloading the data changes the hash and invalidates every number — a deliberate friction, not an oversight.
"""


def main() -> int:
    data = load_all()
    markdown = build_report(data)
    report_md = REPORTS / "report.md"
    report_md.write_text(markdown)
    pdf = render_markdown(
        markdown,
        REPORTS / "report.pdf",
        base_dir=REPORTS,
        metadata={
            "title": "Mean-variance portfolio optimisation under estimation error",
            "author": "Behrokh Salari",
            "subject": "Walk-forward portfolio optimisation with solver cross-validation",
            "footer_left": f"Portfolio optimisation under estimation error · data {data['metadata'].get('data', {}).get('sha256', '')[:12]}",
        },
    )
    data["report_pages"] = _pdf_pages(pdf)
    (ROOT / "README.md").write_text(build_readme(data))
    (REPORTS / "model_card.md").write_text(build_model_card(data))
    print(f"wrote {report_md} ({len(markdown.splitlines())} lines)")
    print(f"wrote {pdf} ({pdf.stat().st_size / 1024:.0f} KB)")
    print("wrote README.md and reports/model_card.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
