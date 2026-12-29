"""The shipped portfolio must be the one the configuration describes.

These tests exist because of a specific failure that is easy to make and impossible to see:
the walk-forward solved the *penalised* problem (the penalty lives in the SLSQP objective,
which reads ``problem.l2_lambda``), while the published full-sample weights were built from
a problem without the penalty. Every table matched, the report rendered, and the weights in
``artifacts/weights.json`` described a different portfolio from the one that was backtested.

So: whatever strategy the pipeline ships, the artefact weights must come from a problem that
carries the same penalty, cap and estimator as the strategy.
"""

from __future__ import annotations

import pathlib
from dataclasses import replace

import numpy as np
import pytest

from portfolio_opt import experiments as ex
from portfolio_opt.config import load_config
from portfolio_opt.data import load_snapshot
from portfolio_opt.optimization import effective_n, solve_max_sharpe_cvxpy
from portfolio_opt.pipeline import _solve_full_sample
from portfolio_opt.strategies import make_strategy


@pytest.fixture(scope="module")
def setup():
    cfg = load_config("config/default.yaml", root=".")
    data = load_snapshot(cfg)
    return cfg, data


def test_shipped_weights_include_the_configured_penalty(setup):
    """With a non-zero penalty the published weights must differ from the unpenalised solve."""
    cfg, data = setup
    assert cfg.optimization.l2_lambda > 0, "this test only means something for a penalised configuration"

    strategy = make_strategy(cfg, name="shipped")
    shipped = _solve_full_sample(data, cfg, strategy)

    unpenalised_problem, _ = ex.build_problem(data, cfg, max_weight=cfg.optimization.max_weight, l2_lambda=0.0)
    unpenalised = solve_max_sharpe_cvxpy(unpenalised_problem).weights

    l1 = float(np.abs(shipped - unpenalised).sum())
    assert l1 > 1e-3, (
        "the shipped weights are indistinguishable from the unpenalised optimum: the penalty "
        "was probably dropped when the problem was built"
    )
    # The penalty pulls toward equal weight, so the shipped book must be at least as
    # diversified as the unpenalised one.
    assert effective_n(shipped) >= effective_n(unpenalised) - 1e-9


def test_shipped_weights_respect_the_cap_and_sum_to_one(setup):
    cfg, data = setup
    weights = _solve_full_sample(data, cfg, make_strategy(cfg, name="shipped"))
    assert list(weights.index) == data.universe, "weights must carry the canonical ticker order"
    assert abs(float(weights.sum()) - 1.0) < 1e-8
    assert float(weights.max()) <= cfg.optimization.max_weight + 1e-8
    assert float(weights.min()) >= -1e-12, "the shipped book is long-only"


def test_zero_penalty_reproduces_the_convex_solution(setup):
    """Sanity check in the other direction: with lambda = 0 both routes must agree."""
    cfg, data = setup
    unpenalised_cfg = replace(cfg, optimization=replace(cfg.optimization, l2_lambda=0.0))
    strategy = make_strategy(unpenalised_cfg, name="cvxpy")
    shipped = _solve_full_sample(data, unpenalised_cfg, strategy)
    problem, _ = ex.build_problem(data, unpenalised_cfg, max_weight=unpenalised_cfg.optimization.max_weight, l2_lambda=0.0)
    convex = solve_max_sharpe_cvxpy(problem).weights
    assert float(np.abs(shipped - convex).sum()) < 1e-4


def test_cli_cannot_overwrite_pipeline_artefacts():
    """A one-off CLI run must not be able to replace the study's own evidence files.

    ``reports/walkforward_metrics.csv`` is quoted by the report and holds the full
    strategy set; the CLI runs a smaller set, so writing to the same path silently
    replaced the evidence with a subset. The names are namespaced and this test pins it.
    """
    from portfolio_opt.backtest_cli import CLI_METRICS_FILE

    assert CLI_METRICS_FILE != "walkforward_metrics.csv"
    pipeline_source = (pathlib.Path(__file__).resolve().parents[1] / "src" / "portfolio_opt" / "pipeline.py").read_text()
    assert "walkforward_metrics.csv" in pipeline_source, "the pipeline must keep writing its own artefact"
