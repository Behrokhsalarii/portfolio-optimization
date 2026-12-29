# Changelog

All notable changes to this project. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project adheres to [semantic versioning](https://semver.org/spec/v2.0.0.html).

Every number quoted here is reproducible from the frozen snapshot
(`sha256 07d490bbcb3b692afbce4a5765dc15b22f0f087d114b3ea3fdc6ba3e87ceb1fd`).

## [1.0.0] — 2026-12-29

First release of the rebuilt study. The previous version of this repository reported a
Sharpe ratio it could not reproduce; this release is organised so that each of its defects
became a test (see "Fixed" below).

### Added

- `src/portfolio_opt/` library: frozen-snapshot loader with label assertions, μ/Σ estimators
  (arithmetic, geometric, CAPM with an explicit market, CAPM with an equal-weight proxy as a
  negative control, Black–Litterman), multi-start SLSQP with analytic gradients, an exact
  CVXPY/Clarabel homogenisation, a PyPortfolioOpt referee, an efficient-frontier tracer with
  LP-bounded endpoints, a Monte-Carlo cloud for visualisation only, a share-accounted
  walk-forward engine, performance and risk metrics, VaR/CVaR with Kupiec coverage tests, and
  a dated discrete allocator.
- `scripts/run_experiments.py` → eleven figures and eighteen tables in `reports/`, plus
  `artifacts/` metadata, weights, frontier and allocation payloads.
- `scripts/build_report.py` → `reports/report.pdf` (16 pages), `reports/report.md`,
  `reports/model_card.md` and this repository's `README.md`, all generated from the same CSVs.
- `scripts/download_data.py` with `--freeze` / `--check`, so the snapshot hash is verifiable
  offline and CI fails if it changes.
- Experiments E1–E10: covariance ablation, split-half stability, μ ablation with cross-evaluation,
  the CAPM identity check, out-of-sample estimator comparison, three-solver agreement, a
  4×3 cap × L2 constraint grid, per-regime breakdowns, accounting reconciliation, risk-free
  sensitivity, block-bootstrap estimation-error stress, a VaR horse race and allocation
  sensitivity across account sizes.
- 65 tests, including golden regressions for the four defects that mattered (CAPM trap, label
  shuffling, daily-reset accounting, look-ahead), determinism and snapshot integrity.
- Two executed notebooks (`01_eda_estimation`, `02_optimization_backtest`), a Streamlit
  explorer (`app/app.py`), a Dockerfile, `docker-compose.yml`, pre-commit hooks and CI that
  runs every documented gate.

### Fixed

- **Cross-validation that validated nothing.** The old notebook compared two *different*
  estimation problems and called the weight difference an error. Same inputs now go to three
  independent solvers: maximum L1 disagreement 5.47e-07 (tolerance 1e-3).
- **A CAPM estimator bound to return equal weights.** With the market proxied by the
  equal-weighted portfolio of the same assets, (μ − r_f) ∝ Σ1 and max-Sharpe = 1/N for any
  data set. Proof, numeric identity (CV 2.84e-16) and a regression test.
- **A backtest that rebalanced to target daily at zero cost.** The engine now holds shares,
  lets weights drift, and charges costs on traded notional; E6 reconciles all three accountings
  (daily reset 12.1× costless, monthly 12.1×, buy-and-hold 31.6× on the same weights).
- **Chart labels attached to the wrong tickers.** Weights carry ticker labels end to end, and a
  shuffle test fails the build if a label is ever dropped.
- **A risk-free rate constant for a decade.** `^IRX` is carried as a daily series; E7 measures
  the sensitivity instead of asserting it.
- **VaR that was never tested.** Exceedance counts and Kupiec p-values for three models at two
  confidence levels: 95% historical passes (5.47% vs 5.00%), 99% Gaussian fails (2.36% vs 1.00%).
- **A published portfolio that was not the one backtested.** The SLSQP objective reads the
  penalty from the problem object, and the full-sample weights were being built from a problem
  without it, so `artifacts/weights.json` described the *unpenalised* optimum while the
  walk-forward reported the penalised one. The penalty now travels inside the problem and
  `tests/test_shipped_configuration.py` fails if it is ever dropped again.
- **An empty Monte-Carlo backdrop.** With a 10% single-name cap almost no uniform Dirichlet draw
  is feasible, so rejection sampling returned zero points and the training CLI plotted nothing.
  The cloud is now drawn on the unconstrained simplex and labelled visualisation-only.
- **A crash on a fresh run.** PyPortfolioOpt is always called from a fresh `EfficientFrontier`
  instance, and the full pipeline runs end to end in CI in about two minutes.

### Known limitations

Survivorship- and selection-biased universe of twelve names over one decade; constant
covariance within each estimation window; flat-bps cost model with no market impact; Gaussian
tails rejected at 99%. The shipped portfolio is deliberately close to 1/N because that is what
the out-of-sample evidence supports. Full disclosure in section 9 of `reports/report.pdf`.
