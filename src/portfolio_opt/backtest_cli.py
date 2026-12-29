"""CLI: walk-forward evaluation with cost sensitivity.

    python -m portfolio_opt.backtest_cli --config config/default.yaml --cost-bps 0 10 25

Prints the out-of-sample table the README quotes (CAGR, volatility, Sharpe against
the T-bill series, Sortino, max drawdown, Calmar, information ratio vs SPY,
turnover) and writes ``reports/backtest_cli_metrics.csv`` plus the per-year table.

The CLI deliberately does **not** write ``reports/walkforward_metrics.csv``: that file is a
pipeline artefact quoted by the report, and a one-off CLI run must not be able to overwrite
the study's own evidence with a different (smaller) strategy set.
Every number is net of the stated cost unless labelled gross.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import metrics
from .backtest import run_walk_forward
from .config import load_config
from .data import load_snapshot
from .strategies import equal_weight_rebalance, make_strategy
from .utils import write_json

# Namespaced so a CLI run can never overwrite the pipeline's artefacts (see module docstring).
CLI_METRICS_FILE = "backtest_cli_metrics.csv"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--cost-bps", type=float, nargs="+", default=None)
    parser.add_argument("--rebalance", choices=["monthly", "quarterly"], default=None)
    parser.add_argument("--max-weight", type=float, default=None)
    parser.add_argument("--l2", type=float, default=None)
    parser.add_argument("--mu", default=None)
    parser.add_argument("--sigma", default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, root=Path(args.config).resolve().parent.parent)
    if args.rebalance:
        from dataclasses import replace

        cfg = replace(cfg, backtest=replace(cfg.backtest, rebalance=args.rebalance))
    if args.cost_bps:
        from dataclasses import replace

        cfg = replace(cfg, experiments=replace(cfg.experiments, cost_grid_bps=tuple(args.cost_bps)))

    data = load_snapshot(cfg)
    rf_daily = data.rf_daily()
    strategy = make_strategy(
        cfg,
        mu_method=args.mu,
        sigma_method=args.sigma,
        max_weight=args.max_weight,
        l2_lambda=args.l2,
        name="custom" if (args.mu or args.sigma or args.max_weight or args.l2) else "shipped",
    )

    rows = []
    for label, rule in (
        (strategy.name, strategy),
        ("1/N (equal weight)", equal_weight_rebalance),
    ):
        for cost in cfg.experiments.cost_grid_bps:
            result = run_walk_forward(data, cfg, rule, name=label, cost_bps=cost)
            bench = result.benchmark_value.pct_change().dropna()
            summary = metrics.performance_summary(
                result.returns_net, rf_daily.reindex(result.returns_net.index), bench, label=label
            )
            rows.append(
                {
                    "strategy": label,
                    "cost_bps": cost,
                    **{k: v for k, v in summary.items() if k != "label"},
                    "annual_turnover": result.annual_turnover,
                    "fees_paid": float(result.costs.sum()),
                }
            )
            if not args.quiet:
                print(
                    f"{label:<28} cost {cost:5.1f}bps | CAGR {100 * summary['cagr']:6.2f}% | "
                    f"vol {100 * summary['annual_volatility']:5.2f}% | Sharpe {summary['sharpe']:5.3f} | "
                    f"maxDD {100 * summary['max_drawdown']:6.2f}% | turnover {100 * result.annual_turnover:5.1f}%"
                )

    # SPY on the identical window.
    reference = run_walk_forward(data, cfg, equal_weight_rebalance, name="ref", cost_bps=0.0)
    window = reference.returns_net.index
    spy = data.benchmark.pct_change().reindex(window).fillna(0.0)
    spy_summary = metrics.performance_summary(spy, rf_daily.reindex(window), label="SPY buy & hold")
    rows.append(
        {
            "strategy": "SPY buy & hold",
            "cost_bps": 0.0,
            **{k: v for k, v in spy_summary.items() if k != "label"},
            "annual_turnover": 0.0,
            "fees_paid": 0.0,
        }
    )

    frame = pd.DataFrame(rows)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.reports_dir / CLI_METRICS_FILE
    frame.set_index(["strategy", "cost_bps"]).to_csv(out, float_format="%.10g")
    write_json(
        cfg.artifacts_dir / "backtest_cli_metadata.json",
        {
            "data": data.meta,
            "rebalance": cfg.backtest.rebalance,
            "window_years": cfg.backtest.window_years,
            "window_type": cfg.backtest.window_type,
            "cost_grid_bps": list(cfg.experiments.cost_grid_bps),
            "rf_protocol": f"T-bill series, mean {data.meta['rf_mean_annual']:.4f}",
            "strategy": strategy.describe(),
            "n_solves": len(strategy.audit),
            "all_solves_succeeded": bool(pd.DataFrame(strategy.audit)["success"].all()),
        },
    )
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
