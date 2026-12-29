"""End-to-end pipeline: train -> cross-validate -> frontier -> walk-forward -> risk -> allocate.

Every artefact the README and the PDF quote is produced here, in one deterministic
run, from the frozen snapshot. ``scripts/run_experiments.py`` is the CLI wrapper;
``train.py`` / ``backtest_cli.py`` / ``allocate.py`` expose the individual stages for
people who want one piece.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import experiments as ex
from . import reporting
from .allocation import allocate_shares
from .config import Config
from .data import PriceData, load_snapshot
from .optimization import (
    Problem,
    capital_market_line,
    cross_validate,
    frontier,
    min_volatility_cross_validate,
    monte_carlo_cloud,
    portfolio_summary,
    solve_max_sharpe_cvxpy,
)
from .risk import rolling_var
from .strategies import Strategy, make_strategy
from .utils import TRADING_DAYS, get_logger, hash_json, package_versions, utc_now_iso, write_json

logger = get_logger("pipeline")


@dataclass
class PipelineOutput:
    """Everything one run produced, kept in memory so the report can reuse the objects."""

    data: PriceData
    shipped_weights: pd.Series
    cross_validation: dict
    frontier: pd.DataFrame
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: dict[str, Path] = field(default_factory=dict)
    summary: dict = field(default_factory=dict)
    backtests: dict = field(default_factory=dict)


def _save(frame: pd.DataFrame, name: str, directory: Path) -> Path:
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=True, float_format="%.10g")
    return path


def run_pipeline(cfg: Config, n_bootstrap_reps: int | None = None, skip_experiments: bool = False) -> PipelineOutput:
    """Run the whole study. Runtime on 2 vCPU / 1 GB: ~2-3 minutes."""
    from dataclasses import replace

    if n_bootstrap_reps is not None:
        cfg = replace(cfg, experiments=replace(cfg.experiments, bootstrap_reps=n_bootstrap_reps))

    reports = cfg.reports_dir
    figures = cfg.figures_dir
    artifacts = cfg.artifacts_dir
    for directory in (reports, figures, artifacts):
        directory.mkdir(parents=True, exist_ok=True)

    data = load_snapshot(cfg)
    logger.info("snapshot ready: %s", data.meta["sha256"][:12])

    # ---------------- Stage 1: estimation + solver cross-validation ----------
    # Cross-validation uses the UNPENALISED problem (lambda = 0) so that the CVXPY
    # homogenisation is exact; the shipped penalised problem is solved by SLSQP and
    # its start-spread is reported instead. This is stated in the report as well.
    cv_problem, _ = ex.build_problem(data, cfg, max_weight=cfg.optimization.max_weight, l2_lambda=0.0)
    cross_validation = cross_validate(cv_problem, n_starts=cfg.optimization.slsqp_starts, seed=cfg.project.seed)
    min_vol_cv = min_volatility_cross_validate(cv_problem, seed=cfg.project.seed)

    # Shipped portfolio: estimate on the full sample with the shipped configuration.
    shipped = solve_max_sharpe_cvxpy(cv_problem) if cfg.optimization.l2_lambda == 0 else None
    shipped_strategy = make_strategy(cfg, name="shipped")
    shipped_weights = _solve_full_sample(data, cfg, shipped_strategy) if shipped is None else shipped.weights

    frontier_frame = frontier(cv_problem, n_points=cfg.optimization.frontier_points)
    # The shipped cap (10%) squeezes the frontier into a narrow arc; the unconstrained
    # frontier is drawn alongside so a reader can see what the constraints cost.
    unconstrained_problem, _ = ex.build_problem(data, cfg, max_weight=1.0, l2_lambda=0.0)
    frontier_unconstrained = frontier(unconstrained_problem, n_points=cfg.optimization.frontier_points)
    cloud = monte_carlo_cloud(unconstrained_problem, n_draws=cfg.experiments.mc_draws, seed=cfg.project.seed)
    cml = capital_market_line(cv_problem, max_vol=float(frontier_frame["volatility"].max()) * 1.15)
    tangency = solve_max_sharpe_cvxpy(cv_problem)

    weights_comparison = _build_weights_comparison(data, cfg, shipped_weights)
    _save(weights_comparison.T, "weights_comparison.csv", reports)
    _save(frontier_frame, "frontier_points.csv", reports)
    _save(
        pd.DataFrame(
            [
                {
                    "problem": "max_sharpe",
                    "solver_a": "slsqp_multistart",
                    "solver_b": "cvxpy_clarabel",
                    "l1": cross_validation["pairwise"]["slsqp_vs_cvxpy"]["l1"],
                    "max_abs": cross_validation["pairwise"]["slsqp_vs_cvxpy"]["max_abs"],
                    "objective_gap": cross_validation["pairwise"]["slsqp_vs_cvxpy"]["objective_gap"],
                    "tolerance": cross_validation["tolerance"],
                    "passed": cross_validation["passed"],
                },
                {
                    "problem": "max_sharpe",
                    "solver_a": "slsqp_multistart",
                    "solver_b": "pypfopt",
                    "l1": cross_validation["pairwise"]["slsqp_vs_pypfopt"]["l1"],
                    "max_abs": cross_validation["pairwise"]["slsqp_vs_pypfopt"]["max_abs"],
                    "objective_gap": cross_validation["pairwise"]["slsqp_vs_pypfopt"]["objective_gap"],
                    "tolerance": cross_validation["tolerance"],
                    "passed": cross_validation["passed"],
                },
                {
                    "problem": "max_sharpe",
                    "solver_a": "cvxpy_clarabel",
                    "solver_b": "pypfopt",
                    "l1": cross_validation["pairwise"]["cvxpy_vs_pypfopt"]["l1"],
                    "max_abs": cross_validation["pairwise"]["cvxpy_vs_pypfopt"]["max_abs"],
                    "objective_gap": cross_validation["pairwise"]["cvxpy_vs_pypfopt"]["objective_gap"],
                    "tolerance": cross_validation["tolerance"],
                    "passed": cross_validation["passed"],
                },
                {
                    "problem": "min_volatility",
                    "solver_a": "slsqp_multistart",
                    "solver_b": "cvxpy_clarabel",
                    "l1": min_vol_cv["distance"]["l1"],
                    "max_abs": min_vol_cv["distance"]["max_abs"],
                    "objective_gap": min_vol_cv["distance"]["objective_gap"],
                    "tolerance": 1e-3,
                    "passed": min_vol_cv["passed"],
                },
            ]
        ),
        "solver_agreement.csv",
        reports,
    )

    # ---------------- Stage 2: figures for the estimation section -----------
    fig_paths: dict[str, Path] = {}
    regime_frame = ex.rolling_regime_frame(data)
    corr_frame = ex.correlation_regimes(data)
    _save(regime_frame.dropna(how="all"), "eda_rolling_regimes.csv", reports)
    _save(corr_frame, "eda_correlation_regimes.csv", reports)
    _save(ex.eda_summary(data, cfg), "eda_asset_statistics.csv", reports)
    fig_paths["regimes"] = reporting.plot_regimes(data, regime_frame.dropna(how="all"), figures / "fig01_regimes.png")
    fig_paths["correlation"] = reporting.plot_correlation_regimes(corr_frame, figures / "fig02_correlation_regimes.png")

    _, _, identity = ex.e2_mu_ablation(data, cfg)
    proxy_problem, _ = ex.build_problem(data, cfg, mu_method="capm_ew_proxy", max_weight=cfg.optimization.max_weight)
    proxy_weights = solve_max_sharpe_cvxpy(proxy_problem).weights
    fig_paths["capm_trap"] = reporting.plot_capm_negative_control(
        proxy_weights, pd.Series(1.0 / data.n_assets, index=data.universe), identity, figures / "fig03_capm_negative_control.png"
    )

    tangency_w = tangency.weights.to_numpy()
    equal_w = np.full(data.n_assets, 1.0 / data.n_assets)
    markers = {
        "tangency (max Sharpe)": (
            cv_problem.portfolio_volatility(tangency_w),
            cv_problem.portfolio_return(tangency_w),
        ),
        "1/N": (cv_problem.portfolio_volatility(equal_w), cv_problem.portfolio_return(equal_w)),
    }
    fig_paths["frontier"] = reporting.plot_frontier(
        frontier_frame,
        cloud,
        cml,
        markers,
        figures / "fig04_efficient_frontier.png",
        rf=cv_problem.rf_annual,
        unconstrained=frontier_unconstrained,
    )
    fig_paths["weights"] = reporting.plot_weight_comparison(
        weights_comparison, figures / "fig05_weights_by_estimator.png", "Weights by estimator (labels taken from the weight index)"
    )

    # ---------------- Stage 3: walk-forward horse race ----------------------
    aggregate, regime_breakdown, payload = ex.e5_horse_race(data, cfg)
    results = payload["results"]
    spy = payload["spy"]
    _save(aggregate.set_index(["strategy", "cost_bps"]), "walkforward_metrics.csv", reports)
    _save(regime_breakdown, "e5_regime_breakdown.csv", reports)

    shipped_result = results["shipped (regularised max-Sharpe)"]
    year_table = reporting.year_table(
        shipped_result.returns_net,
        data.benchmark.pct_change(),
        data.rf_daily(),
    )
    _save(year_table, "walkforward_by_year.csv", reports)
    fig_paths["equity"] = reporting.plot_equity_curves(results, spy, figures / "fig06_equity_curves.png", cfg.backtest.initial_capital)
    fig_paths["rolling_sharpe"] = reporting.plot_rolling_sharpe(
        shipped_result.returns_net, spy, data.rf_daily(), figures / "fig07_rolling_sharpe.png"
    )
    fig_paths["costs"] = reporting.plot_cost_sensitivity(aggregate, figures / "fig08_cost_sensitivity.png")

    # ---------------- Stage 4: risk analytics -------------------------------
    var_table = ex.e9_var_horse_race(shipped_result.returns_net, cfg)
    _save(var_table, "e9_var_horse_race.csv", reports)
    var_95 = rolling_var(shipped_result.returns_net, alpha=0.95, window=TRADING_DAYS, method="historical")
    fig_paths["var"] = reporting.plot_var_exceptions(
        shipped_result.returns_net, var_95, 0.95, figures / "fig09_var_exceptions.png"
    )

    # ---------------- Stage 5: allocation in practice -----------------------
    allocation = allocate_shares(
        data,
        shipped_weights,
        cfg.allocation,
        weights_version=_weights_version(cfg, data, shipped_weights),
    )
    allocation_frame = allocation.to_frame()
    _save(allocation_frame, "allocation_100k.csv", reports)
    e10 = ex.e10_allocation(data, cfg, shipped_weights)
    _save(e10.set_index("capital"), "e10_allocation_sensitivity.csv", reports)

    # ---------------- Stage 6: remaining experiments ------------------------
    tables: dict[str, pd.DataFrame] = {
        "walker_aggregate": aggregate,
        "regime_breakdown": regime_breakdown,
        "var": var_table,
        "allocation": e10,
        "by_year": year_table,
    }
    if not skip_experiments:
        e1, e1_split = ex.e1_sigma_ablation(data, cfg)
        _save(e1.set_index("sigma"), "e1_sigma_ablation.csv", reports)
        _save(e1_split.set_index("sigma"), "e1_split_half_stability.csv", reports)
        e2, e2_cross, e2_identity = ex.e2_mu_ablation(data, cfg)
        _save(e2.set_index("mu"), "e2_mu_ablation.csv", reports)
        _save(e2_cross, "e2_cross_evaluated_sharpe.csv", reports)
        _save(e2_identity, "e2_negative_control_identity.csv", reports)
        e3 = ex.e3_solver_agreement(data, cfg)
        _save(e3, "e3_solver_agreement_full.csv", reports)
        e3_cov, _ = ex.e3_frontier_coverage(data, cfg)
        e4 = ex.e4_constraints_grid(data, cfg)
        _save(e4.set_index(["max_weight", "l2_lambda"]), "e4_constraints_grid.csv", reports)
        e6 = ex.e6_accounting_reconciliation(data, cfg, shipped_weights)
        _save(e6.set_index("accounting"), "e6_accounting_reconciliation.csv", reports)
        fig_paths["accounting"] = reporting.plot_accounting_reconciliation(
            e6, e6.attrs["end_weights_buy_and_hold"], figures / "fig10_accounting_reconciliation.png"
        )
        e7 = ex.e7_rf_sensitivity(data, cfg)
        _save(e7.set_index("rf_protocol"), "e7_rf_sensitivity.csv", reports)
        e8 = ex.e8_estimation_error(data, cfg)
        _save(e8, "e8_estimation_error.csv", reports)
        fig_paths["bootstrap"] = reporting.plot_bootstrap_stability(e8, figures / "fig11_estimation_error_stress.png")
        e2b = ex.e2b_estimator_oos(data, cfg)
        _save(e2b.set_index("mu"), "e2b_estimator_oos.csv", reports)
        tables.update(
            {
                "e1": e1,
                "e1_split": e1_split,
                "e2": e2,
                "e2_cross": e2_cross,
                "e2_identity": e2_identity,
                "e3": e3,
                "e3_coverage": pd.DataFrame([e3_cov]),
                "e4": e4,
                "e6": e6,
                "e7": e7,
                "e8": e8,
                "e2b": e2b,
                "correlation": corr_frame,
            }
        )

    # ---------------- Stage 7: headline summary + provenance ----------------
    headline = _headline_table(aggregate, cfg)
    _save(headline.set_index("strategy"), "headline_table.csv", reports)
    summary = _build_summary(
        cfg=cfg,
        data=data,
        aggregate=aggregate,
        cross_validation=cross_validation,
        min_vol_cv=min_vol_cv,
        weights_comparison=weights_comparison,
        shipped_weights=shipped_weights,
        frontier_frame=frontier_frame,
        problem=cv_problem,
        var_table=var_table,
        allocation_summary=allocation.summary(),
        tables=tables,
    )
    write_json(reports / "results_summary.json", summary)

    # Provenance for every optimisation the shipped walk-forward performed.
    solve_audit = shipped_result.solver_audit if shipped_result.solver_audit is not None else pd.DataFrame()
    if len(solve_audit):
        _save(solve_audit, "solver_audit_shipped.csv", artifacts)

    metadata = {
        "project": cfg.project.name,
        "generated_utc": utc_now_iso(),
        "config": cfg.to_dict() if hasattr(cfg, "to_dict") else _config_dict(cfg),
        "data": data.meta,
        "package_versions": package_versions(),
        "shipped_weights": shipped_weights.to_dict(),
        "weights_version": _weights_version(cfg, data, shipped_weights),
        "solver_audit_all_success": bool(solve_audit["success"].all()) if len(solve_audit) else False,
        "n_solves": len(solve_audit),
        "solver_audit_path": "artifacts/solver_audit_shipped.csv",
        "seed": cfg.project.seed,
        "determinism_hash": hash_json({"weights": shipped_weights.round(12).to_dict(), "summary": summary.get("headline", {})}),
    }
    write_json(artifacts / "metadata.json", metadata)
    write_json(artifacts / "weights.json", {"weights": shipped_weights.to_dict(), "version": metadata["weights_version"]})
    frontier_frame.to_parquet(artifacts / "frontier.parquet", index=False)
    write_json(artifacts / "allocation_100k.json", allocation.summary())

    logger.info("pipeline complete: %d figures, %d tables", len(fig_paths), len(tables))
    return PipelineOutput(
        data=data,
        shipped_weights=shipped_weights,
        cross_validation=cross_validation,
        frontier=frontier_frame,
        tables=tables,
        figures=fig_paths,
        summary=summary,
        backtests=results,
    )


def _solve_full_sample(data: PriceData, cfg: Config, strategy: Strategy) -> pd.Series:
    """Solve the shipped (possibly penalised) problem on the whole sample at the last date.

    The penalty has to travel *inside the problem*, not only inside the strategy: the
    SLSQP objective reads ``problem.l2_lambda``, so building the problem without it would
    quietly publish the unpenalised portfolio while the walk-forward reported the
    penalised one. ``tests/test_shipped_configuration.py`` pins this down.
    """
    from .strategies import solve

    problem, _ = ex.build_problem(
        data,
        cfg,
        max_weight=strategy.constraints.max_weight,
        l2_lambda=strategy.l2_lambda,
    )
    result = solve(problem, strategy)
    return result.weights


def _weights_version(cfg: Config, data: PriceData, weights: pd.Series) -> str:
    payload = {
        "weights": {k: round(float(v), 10) for k, v in weights.items()},
        "mu": cfg.estimation.mu,
        "sigma": cfg.estimation.sigma,
        "max_weight": cfg.optimization.max_weight,
        "l2": cfg.optimization.l2_lambda,
        "data_sha256": data.meta.get("sha256"),
    }
    return hash_json(payload)[:12]


def _build_weights_comparison(data: PriceData, cfg: Config, shipped_weights: pd.Series) -> pd.DataFrame:
    """One labelled frame with every estimator/solver/constraint variant (F-03 regression)."""
    columns: dict[str, pd.Series] = {}
    for mu_method in ("arithmetic", "geometric", "capm_spy", "capm_ew_proxy"):
        problem, _ = ex.build_problem(data, cfg, mu_method=mu_method)
        columns[f"mu={mu_method}"] = solve_max_sharpe_cvxpy(problem).weights
    for sigma_method in ("sample", "oas"):
        problem, _ = ex.build_problem(data, cfg, sigma_method=sigma_method)
        columns[f"sigma={sigma_method}"] = solve_max_sharpe_cvxpy(problem).weights
    unconstrained_problem, _ = ex.build_problem(data, cfg, mu_method="arithmetic", max_weight=1.0)
    columns["mu=arithmetic|cap=unconstrained"] = solve_max_sharpe_cvxpy(unconstrained_problem).weights
    columns["shipped (penalised, SLSQP)"] = shipped_weights
    columns["1/N"] = pd.Series(1.0 / data.n_assets, index=data.universe)
    frame = pd.DataFrame(columns, index=data.universe)
    frame.index.name = "ticker"
    return frame


def _headline_table(aggregate: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """The README headline: shipped strategy vs SPY vs 1/N, net of the shipped cost."""
    keep = [
        "shipped (regularised max-Sharpe)",
        "1/N (equal weight, same calendar)",
        "max-Sharpe unregularised (CAPM-SPY, LW)",
        "min-variance (LW)",
        "risk parity (LW)",
        "SPY buy & hold",
    ]
    block = aggregate[aggregate["strategy"].isin(keep) & (aggregate["cost_bps"] == cfg.backtest.cost_bps)]
    spy_row = aggregate[(aggregate["strategy"] == "SPY buy & hold") & (aggregate["cost_bps"] == 0.0)]
    block = pd.concat([block, spy_row]).drop_duplicates(subset=["strategy"], keep="first")
    columns = [
        "strategy",
        "cost_bps",
        "cagr",
        "annual_volatility",
        "sharpe",
        "sortino",
        "max_drawdown",
        "calmar",
        "information_ratio",
        "annual_turnover",
        "start",
        "end",
    ]
    out = block[columns].copy()
    out = out.sort_values("sharpe", ascending=False)
    return out


def _build_summary(**kwargs) -> dict:
    cfg: Config = kwargs["cfg"]
    data: PriceData = kwargs["data"]
    aggregate: pd.DataFrame = kwargs["aggregate"]
    shipped_weights: pd.Series = kwargs["shipped_weights"]
    problem: Problem = kwargs["problem"]

    def row(strategy: str, cost: float | None = None) -> dict:
        block = aggregate[aggregate["strategy"] == strategy]
        if cost is not None:
            block = block[block["cost_bps"] == cost]
        return block.iloc[0].to_dict() if len(block) else {}

    shipped = row("shipped (regularised max-Sharpe)", cfg.backtest.cost_bps)
    bench = row("SPY buy & hold")
    equal = row("1/N (equal weight, same calendar)", cfg.backtest.cost_bps)
    unreg = row("max-Sharpe unregularised (CAPM-SPY, LW)", cfg.backtest.cost_bps)

    var_table: pd.DataFrame = kwargs["var_table"]
    var95 = var_table[(var_table["confidence_pct"] == 95) & (var_table["method"] == "historical")].iloc[0]
    var99 = var_table[(var_table["confidence_pct"] == 99) & (var_table["method"] == "historical")].iloc[0]

    return {
        "generated_utc": utc_now_iso(),
        "data_hash": data.meta.get("sha256"),
        "window": data.meta.get("window"),
        "headline": {
            "shipped": shipped,
            "spy": bench,
            "equal_weight": equal,
            "unregularised": unreg,
            "cost_bps": cfg.backtest.cost_bps,
            "rebalance": cfg.backtest.rebalance,
            "rf_protocol": f"13-week T-bill series (mean {data.meta['rf_mean_annual']:.4f})",
        },
        "solver_agreement": kwargs["cross_validation"]["pairwise"],
        "solver_agreement_passed": kwargs["cross_validation"]["passed"],
        "min_vol_agreement": kwargs["min_vol_cv"]["distance"],
        "shipped_weights": shipped_weights.to_dict(),
        "shipped_portfolio": portfolio_summary(problem, shipped_weights),
        "frontier": {
            "min_variance_return": float(kwargs["frontier_frame"].attrs.get("min_variance_return", np.nan)),
            "max_feasible_return": float(kwargs["frontier_frame"].attrs.get("max_feasible_return", np.nan)),
            "points": len(kwargs["frontier_frame"]),
            "all_optimal": bool((kwargs["frontier_frame"]["status"] == "optimal").all()),
        },
        "var_95_historical": {
            "exceedance_rate": float(var95["oos_exceedance_rate"]),
            "expected": float(var95["expected_rate"]),
            "kupiec_p": float(var95["kupiec_p_value"]),
            "var_dollars": float(var95["in_sample_var_dollars"]),
        },
        "var_99_historical": {
            "exceedance_rate": float(var99["oos_exceedance_rate"]),
            "expected": float(var99["expected_rate"]),
            "kupiec_p": float(var99["kupiec_p_value"]),
            "var_dollars": float(var99["in_sample_var_dollars"]),
        },
        "allocation": kwargs["allocation_summary"],
        "tables": {name: len(frame) for name, frame in kwargs["tables"].items()},
    }


def _config_dict(cfg: Config) -> dict:
    """Serialise the frozen config dataclasses without Pydantic."""
    from dataclasses import asdict, is_dataclass

    def convert(obj):
        if is_dataclass(obj):
            return {k: convert(v) for k, v in asdict(obj).items()}
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, tuple):
            return [convert(v) for v in obj]
        return obj

    return json.loads(json.dumps(convert(cfg), default=str))
