"""Typed configuration objects loaded from ``config/*.yaml``.

Why not a dictionary? Because the original notebook threaded six loosely related
variables through thirty-five cells, and a typo in one of them (``risk_free=0.2``
instead of ``0.02``) would silently change every Sharpe ratio in the project.
Here a missing or mistyped key fails at load time, before any number is printed.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import yaml

from .utils import TRADING_DAYS


@dataclass(frozen=True)
class DataConfig:
    snapshot: str = "data/prices_snapshot.parquet"
    universe: tuple[str, ...] = ()
    benchmark: str = "SPY"
    rf_ticker: str = "^IRX"
    start: str = "2015-01-02"
    end: str = "2026-12-28"
    min_observations: int = 1500

    def __post_init__(self) -> None:
        if self.benchmark in self.universe:
            raise ValueError("benchmark must not be part of the investable universe")
        if self.rf_ticker in self.universe:
            raise ValueError("risk-free series must not be part of the investable universe")
        if len(set(self.universe)) != len(self.universe):
            raise ValueError("universe contains duplicates")


@dataclass(frozen=True)
class ReturnsConfig:
    convention: Literal["simple", "log"] = "simple"
    trading_days: int = TRADING_DAYS


@dataclass(frozen=True)
class EstimationConfig:
    mu: str = "capm_spy"
    sigma: str = "ledoit_wolf"
    shrinkage_target: str = "constant_variance"
    # Black-Litterman is shipped as an option only: views must be declared here,
    # with an explicit confidence, or the estimator is not used at all.
    bl_tau: float = 0.05
    bl_views: tuple[tuple[str, float], ...] = ()
    bl_view_confidence: float = 0.5


@dataclass(frozen=True)
class OptimizationConfig:
    objective: str = "max_sharpe"
    max_weight: float = 0.20
    min_weight: float = 0.0
    l2_lambda: float = 0.0
    l2_reference: Literal["equal_weight", "previous"] = "equal_weight"
    long_only: bool = True
    frontier_points: int = 60
    slsqp_starts: int = 8

    def __post_init__(self) -> None:
        if self.max_weight <= 0 or self.max_weight > 1:
            raise ValueError("max_weight must be in (0, 1]")
        if self.min_weight < 0 or self.min_weight > self.max_weight:
            raise ValueError("min_weight must be >= 0 and <= max_weight")
        if self.l2_lambda < 0:
            raise ValueError("l2_lambda must be non-negative")


@dataclass(frozen=True)
class BacktestConfig:
    window_years: int = 5
    window_type: Literal["rolling", "expanding"] = "rolling"
    rebalance: Literal["monthly", "quarterly"] = "monthly"
    cost_bps: float = 10.0
    rebalance_band: float = 0.0
    initial_capital: float = 1_000_000.0
    rf_mode: Literal["series", "constant"] = "series"
    rf_constant: float = 0.02

    def __post_init__(self) -> None:
        if self.window_years < 1:
            raise ValueError("window_years must be >= 1")
        if self.cost_bps < 0:
            raise ValueError("cost_bps must be non-negative")
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be positive")


@dataclass(frozen=True)
class RiskConfig:
    confidence: tuple[float, ...] = (0.95, 0.99)
    horizon_days: int = 1
    notional: float = 1_000_000.0
    ewma_halflife: int = 63


@dataclass(frozen=True)
class AllocationConfig:
    capital: float = 100_000.0
    fee_bps: float = 5.0
    lot_size: int = 1
    cash_buffer_pct: float = 0.0

    def __post_init__(self) -> None:
        if self.lot_size < 1:
            raise ValueError("lot_size must be >= 1")
        if not 0 <= self.cash_buffer_pct < 1:
            raise ValueError("cash_buffer_pct must be in [0, 1)")


@dataclass(frozen=True)
class ExperimentsConfig:
    cost_grid_bps: tuple[float, ...] = (0.0, 5.0, 10.0, 25.0)
    max_weight_grid: tuple[float, ...] = (1.0, 0.30, 0.20, 0.10)
    l2_grid: tuple[float, ...] = (0.0, 0.25, 1.0)
    rf_sensitivity: tuple[float, ...] = (0.0, 0.02, 0.04)
    mc_draws: int = 20_000
    bootstrap_reps: int = 200


@dataclass(frozen=True)
class ProjectConfig:
    name: str = "portfolio-optimization"
    seed: int = 20260101


@dataclass(frozen=True)
class Config:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    data: DataConfig = field(default_factory=DataConfig)
    returns: ReturnsConfig = field(default_factory=ReturnsConfig)
    estimation: EstimationConfig = field(default_factory=EstimationConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    allocation: AllocationConfig = field(default_factory=AllocationConfig)
    experiments: ExperimentsConfig = field(default_factory=ExperimentsConfig)
    root: Path = field(default_factory=Path.cwd)

    # -- path helpers -----------------------------------------------------
    @property
    def data_path(self) -> Path:
        return self.root / self.data.snapshot

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    @property
    def artifacts_dir(self) -> Path:
        return self.root / "artifacts"

    # -- construction -----------------------------------------------------
    def replace(self, **overrides: Any) -> Config:
        """Return a copy with nested overrides, e.g. ``cfg.replace(backtest={'cost_bps': 25})``.

        Nested dictionaries are merged into their dataclasses rather than
        replacing them wholesale, which keeps experiment sweeps one-liners.
        """
        merged = {
            "project": self.project,
            "data": self.data,
            "returns": self.returns,
            "estimation": self.estimation,
            "optimization": self.optimization,
            "backtest": self.backtest,
            "risk": self.risk,
            "allocation": self.allocation,
            "experiments": self.experiments,
            "root": self.root,
        }
        for key, value in overrides.items():
            if key not in merged:
                raise KeyError(f"unknown config section: {key}")
            current = merged[key]
            if isinstance(value, dict):
                merged[key] = replace(current, **value)
            else:
                merged[key] = value
        return Config(**merged)


def _coerce(section: dict[str, Any]) -> dict[str, Any]:
    """Turn YAML lists into tuples for the frozen dataclasses."""
    out: dict[str, Any] = {}
    for key, value in section.items():
        out[key] = tuple(value) if isinstance(value, list) else value
    return out


def load_config(path: str | Path = "config/default.yaml", root: str | Path | None = None) -> Config:
    """Load a YAML config. ``root`` defaults to the project root (config's parent's parent)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    project_root = Path(root) if root is not None else path.resolve().parent.parent
    return Config(
        project=ProjectConfig(**_coerce(raw.get("project", {}))),
        data=DataConfig(**_coerce(raw.get("data", {}))),
        returns=ReturnsConfig(**_coerce(raw.get("returns", {}))),
        estimation=EstimationConfig(**_coerce(raw.get("estimation", {}))),
        optimization=OptimizationConfig(**_coerce(raw.get("optimization", {}))),
        backtest=BacktestConfig(**_coerce(raw.get("backtest", {}))),
        risk=RiskConfig(**_coerce(raw.get("risk", {}))),
        allocation=AllocationConfig(**_coerce(raw.get("allocation", {}))),
        experiments=ExperimentsConfig(**_coerce(raw.get("experiments", {}))),
        root=project_root,
    )
