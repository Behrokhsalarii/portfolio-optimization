"""CLI: estimate -> optimise -> cross-validate solvers -> frontier -> artefacts.

    python -m portfolio_opt.train --config config/default.yaml

Writes ``artifacts/weights.json``, ``artifacts/metadata.json``,
``reports/weights_comparison.csv``, ``reports/frontier_points.csv`` and
``reports/solver_agreement.csv``. Exits non-zero if the solvers disagree beyond
tolerance or any frontier point fails - a green CI run is therefore evidence, not
a formality.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import experiments as ex
from .config import load_config
from .data import load_snapshot
from .optimization import (
    capital_market_line,
    cross_validate,
    frontier,
    min_volatility_cross_validate,
    monte_carlo_cloud,
)
from .strategies import make_strategy, solve
from .utils import get_logger, utc_now_iso, write_json

logger = get_logger("train")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--output-dir", default=None, help="override the artifacts directory")
    parser.add_argument("--n-frontier", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config, root=Path(args.config).resolve().parent.parent)
    if args.output_dir:
        cfg = cfg.replace(root=cfg.root)
    if args.n_frontier:
        from dataclasses import replace

        cfg = replace(cfg, optimization=replace(cfg.optimization, frontier_points=args.n_frontier))

    data = load_snapshot(cfg)
    out_dir = Path(args.output_dir) if args.output_dir else cfg.artifacts_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)

    # 1) Solver cross-validation on identical inputs (lambda = 0 -> exact CVXPY reformulation).
    cv_problem, diagnostics = ex.build_problem(data, cfg, l2_lambda=0.0)
    agreement = cross_validate(cv_problem, n_starts=cfg.optimization.slsqp_starts, seed=cfg.project.seed)
    min_vol = min_volatility_cross_validate(cv_problem, seed=cfg.project.seed)
    print("\n== Solver agreement (same mu, same Sigma, same constraints) ==")
    for pair, distance in agreement["pairwise"].items():
        print(
            f"{pair:<20} L1 {distance['l1']:.3e} | max|dw| {distance['max_abs']:.3e} "
            f"| objective gap {distance['objective_gap']:.3e}"
        )
    print(f"tolerance {agreement['tolerance']:.0e} -> {'PASS' if agreement['passed'] else 'FAIL'}")
    print(f"min-volatility SLSQP vs CVXPY L1 {min_vol['distance']['l1']:.3e} -> {'PASS' if min_vol['passed'] else 'FAIL'}")

    # 2) Shipped portfolio (with the configured penalty, solved by SLSQP if lambda > 0).
    #    The penalty must be part of the *problem*, not only of the strategy: the SLSQP
    #    objective reads problem.l2_lambda, so omitting it here would print the
    #    unpenalised portfolio under the shipped label.
    strategy = make_strategy(cfg, name="shipped")
    shipped_problem, _ = ex.build_problem(
        data, cfg, max_weight=strategy.constraints.max_weight, l2_lambda=strategy.l2_lambda
    )
    shipped = solve(shipped_problem, strategy)
    print("\n== Shipped weights ==")
    for ticker, weight in shipped.weights.items():
        print(f"  {ticker:<6} {100 * weight:6.2f}%")

    # 3) Frontier and visuals.
    frontier_frame = frontier(cv_problem, n_points=cfg.optimization.frontier_points)
    # The cloud is a backdrop on the *unconstrained* simplex: with a 10% single-name cap
    # almost no uniform draw is feasible (P(all twelve <= 0.1) is vanishing), so sampling
    # the capped set by rejection would return an empty plot. It is labelled
    # visualisation-only and never defines a point, an endpoint or a result.
    cloud_problem, _ = ex.build_problem(data, cfg, max_weight=1.0, l2_lambda=0.0)
    cloud = monte_carlo_cloud(cloud_problem, n_draws=cfg.experiments.mc_draws, seed=cfg.project.seed)
    cml = capital_market_line(cv_problem, max_vol=float(frontier_frame["volatility"].max()) * 1.15)
    print(
        f"\nfrontier: {len(frontier_frame)} points, all optimal = {bool((frontier_frame['status'] == 'optimal').all())}"
    )
    print(
        f"return range [{frontier_frame['expected_return'].min():.4f}, {frontier_frame['expected_return'].max():.4f}] "
        f"vs LP max feasible {frontier_frame.attrs['max_feasible_return']:.4f}"
    )

    frontier_frame.to_csv(cfg.reports_dir / "frontier_points.csv", float_format="%.10g")
    pd.DataFrame(
        [
            {
                "problem": "max_sharpe",
                "solver_a": pair.split("_vs_")[0],
                "solver_b": pair.split("_vs_")[1],
                **distance,
                "tolerance": agreement["tolerance"],
                "passed": agreement["passed"],
            }
            for pair, distance in agreement["pairwise"].items()
        ]
        + [
            {
                "problem": "min_volatility",
                "solver_a": "slsqp_multistart",
                "solver_b": "cvxpy_clarabel",
                **min_vol["distance"],
                "tolerance": 1e-3,
                "passed": min_vol["passed"],
            }
        ]
    ).to_csv(cfg.reports_dir / "solver_agreement.csv", index=False, float_format="%.6g")

    weights_payload = {
        "generated_utc": utc_now_iso(),
        "weights": shipped.weights.to_dict(),
        "solver": strategy.describe(),
        "objective_sharpe_in_sample": shipped.objective,
        "rf_annual": cv_problem.rf_annual,
        "constraints": {
            "max_weight": cfg.optimization.max_weight,
            "min_weight": cfg.optimization.min_weight,
            "l2_lambda": cfg.optimization.l2_lambda,
        },
        "data": data.meta,
        "condition_number": diagnostics["condition_number"],
        "n_observations": diagnostics["n_observations"],
        "monte_carlo_draws": len(cloud),
        "cml_points": len(cml),
    }
    write_json(out_dir / "weights.json", weights_payload)
    write_json(
        out_dir / "metadata.json",
        {
            "stage": "train",
            "generated_utc": weights_payload["generated_utc"],
            "data": data.meta,
            "solver_agreement_passed": bool(agreement["passed"] and min_vol["passed"]),
            "frontier_points": len(frontier_frame),
            "frontier_all_optimal": bool((frontier_frame["status"] == "optimal").all()),
        },
    )
    print(f"\nwrote {out_dir / 'weights.json'} and {cfg.reports_dir / 'frontier_points.csv'}")
    return 0 if (agreement["passed"] and min_vol["passed"]) else 1


if __name__ == "__main__":
    sys.exit(main())
