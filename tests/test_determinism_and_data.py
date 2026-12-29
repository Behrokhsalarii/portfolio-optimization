"""G4 determinism and the data-contract tests (G1 parts that need the frozen snapshot)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from portfolio_opt.config import load_config
from portfolio_opt.data import DataContractError, load_snapshot
from portfolio_opt.optimization import Constraints, Problem, monte_carlo_cloud, solve_max_sharpe_cvxpy

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data" / "prices_snapshot.parquet"


@pytest.fixture
def cfg():
    return load_config(ROOT / "config" / "default.yaml", root=ROOT)


@pytest.mark.skipif(not SNAPSHOT.exists(), reason="frozen snapshot not present")
def test_snapshot_loads_with_the_declared_contract(cfg) -> None:
    data = load_snapshot(cfg)
    assert list(data.prices.columns) == list(cfg.data.universe)
    assert data.prices.index.is_monotonic_increasing
    assert not data.prices.index.duplicated().any()
    assert data.prices.notna().all().all()
    assert (data.prices > 0).all().all()
    assert data.benchmark.notna().all()
    assert data.rf_annual.between(-0.05, 0.25).all()
    assert len(data.meta["sha256"]) == 64


@pytest.mark.skipif(not SNAPSHOT.exists(), reason="frozen snapshot not present")
def test_no_zero_filled_returns(cfg) -> None:
    """A row is dropped for every asset or not at all; returns are never zero-filled."""
    data = load_snapshot(cfg)
    raw = pd.read_parquet(SNAPSHOT)
    dropped = raw.index.difference(data.prices.index)
    assert len(dropped) == data.meta["rows_dropped"]
    returns = data.returns
    # Zero-return days exist only if the market actually printed an unchanged close.
    assert (returns == 0).sum().sum() < 0.01 * returns.size


@pytest.mark.skipif(not SNAPSHOT.exists(), reason="frozen snapshot not present")
def test_two_runs_produce_identical_weights(cfg) -> None:
    data = load_snapshot(cfg)
    problem = Problem(
        mu=data.returns.mean() * 252,
        sigma=data.returns.cov() * 252,
        rf_annual=0.02,
        constraints=Constraints(max_weight=0.3),
    )
    first = solve_max_sharpe_cvxpy(problem).weights
    second = solve_max_sharpe_cvxpy(problem).weights
    assert float(np.abs(first - second).max()) < 1e-12


def test_monte_carlo_is_seed_reproducible() -> None:
    tickers = list("ABCDE")
    sigma = pd.DataFrame(np.eye(5) * 0.04, index=tickers, columns=tickers)
    mu = pd.Series(np.linspace(0.05, 0.12, 5), index=tickers)
    problem = Problem(mu=mu, sigma=sigma, rf_annual=0.02, constraints=Constraints(max_weight=1.0))
    a = monte_carlo_cloud(problem, n_draws=1000, seed=42)
    b = monte_carlo_cloud(problem, n_draws=1000, seed=42)
    pd.testing.assert_frame_equal(a, b)
    c = monte_carlo_cloud(problem, n_draws=1000, seed=43)
    assert not a.equals(c)


def test_snapshot_hash_matches_the_data_card(cfg) -> None:
    """The committed parquet must hash to the value recorded in data/snapshot_metadata.json."""
    import json

    from portfolio_opt.utils import sha256_file

    meta_path = ROOT / "data" / "snapshot_metadata.json"
    if not SNAPSHOT.exists() or not meta_path.exists():
        pytest.skip("snapshot or metadata missing")
    expected = json.loads(meta_path.read_text())["sha256"]
    assert sha256_file(SNAPSHOT) == expected


def test_missing_snapshot_raises_a_helpful_error(tmp_path, cfg) -> None:
    broken = cfg.replace(root=tmp_path)
    with pytest.raises(FileNotFoundError, match="snapshot"):
        load_snapshot(broken)


def test_duplicate_tickers_rejected() -> None:
    from portfolio_opt.data import assert_canonical_order

    frame = pd.DataFrame(np.ones((3, 2)), columns=["A", "A"])
    with pytest.raises(DataContractError):
        assert_canonical_order(frame, ["A", "A"])
