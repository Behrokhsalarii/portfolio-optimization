# Portfolio optimisation under estimation error

**A walk-forward, share-accounted mean–variance study with solver cross-validation, a documented CAPM negative control, and exception-tested risk analytics.**

[![CI](https://github.com/Behrokhsalarii/portfolio-optimization/actions/workflows/ci.yml/badge.svg)](https://github.com/Behrokhsalarii/portfolio-optimization/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> **Read this before any number below.** The universe is twelve US large caps that are index members *today*, projected back to 2015-01-02. Every performance figure is survivorship- and selection-biased. The methodology (solver agreement, the CAPM trap, VaR coverage, accounting reconciliation) does not depend on the universe; the returns do. Full disclosure in [`data/README.md`](data/README.md) and §2.3 of the [report](reports/report.pdf).

## What this is

A complete, reproducible research pipeline: a small library (`src/portfolio_opt/`) that estimates, optimises, backtests, measures risk and allocates; scripts and CLIs that turn a frozen data snapshot into CSVs, figures and a 16-page PDF report; and 65 tests that defend the claims most likely to be wrong.

It exists because the previous version of this repository *looked* finished and was not. Its "cross-validation" compared two different estimation problems; its CAPM estimator was bound by a library default to return equal weights; its backtest reset to target weights every day at zero cost while its allocation was buy-and-hold; its chart labels were attached to the wrong tickers; and it crashed on a fresh run. Every one of those is now a test.

## Headline results

Out-of-sample, net of 10bps, monthly rebalancing, 2020-02-03 → 2026-12-24:

| strategy | CAGR | vol | Sharpe | Sortino | max DD | IR vs SPY | turnover p.a. |
|---|---|---|---|---|---|---|---|
| **shipped — regularised max-Sharpe (CAPM-SPY μ, Ledoit–Wolf Σ, 10% cap, L2 λ = 1)** | **20.03%** | **20.01%** | **0.872** | 1.250 | -32.25% | **0.798** | 77% |
| 1/N equal weight — same calendar and costs | 21.12% | 20.30% | 0.906 | 1.300 | -31.48% | 0.893 | 77% |
| max-Sharpe, unregularised | 18.32% | 20.31% | 0.791 | 1.132 | -34.09% | 0.579 | 78% |
| SPY buy & hold | 14.50% | 20.21% | 0.631 | 0.889 | -33.72% | — | 0% |

*Risk-free: 13-week T-bill series (2.11% mean). Costs: 10bps on traded notional, one side. Estimation window: rolling 5 years. Data hash `07d490bbcb3b692a…`.*

**The result is not the one a marketing page would print, and that is the point:**

- Optimisation **beats the index**: 5.5pp of extra CAGR at the same volatility, information ratio 0.80.
- Optimisation **loses to 1/N**: 0.906 versus 0.872 Sharpe. With twelve names and estimation error that dominates, naive diversification wins — the DeMiguel–Garlappi–Uppal result, reproduced rather than assumed.
- Naive (unregularised) optimisation is the worst of the three: 0.791.

Verified claims from the same run:

| claim | measurement |
|---|---|
| Three independent solvers agree on identical inputs | L1 distance **5.47e-07** (tolerance 1e-3): SLSQP multi-start vs CVXPY/Clarabel vs PyPortfolioOpt |
| The CAPM equal-weight trap is real and is now a test | (μ − r_f)/(Σ1) constant at **0.4953** for all 12 assets (CV 2.84e-16) → max-Sharpe = 1/N by construction |
| The frontier spans the true feasible set | 60 points, **all optimal**, 12.68% → 15.11% (= LP bound) |
| VaR is calibrated where it should be | 95% historical: 5.47% breaches vs 5.00% expected (Kupiec p = 0.42) |
| VaR fails where it should fail | 99% Gaussian: 2.36% breaches vs 1.00% expected (Kupiec p < 0.001) |
| Estimation error is measurable | bootstrap L1 drift 0.89 unregularised vs 0.18 shipped |
| Accounting matters | same weights: 12.0× daily-reset (costless) vs 31.8× buy-and-hold drift |

## Quick start

```bash
git clone https://github.com/Behrokhsalarii/portfolio-optimization && cd portfolio-optimization
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt

python scripts/download_data.py --check    # verify the frozen snapshot (offline)
python scripts/run_experiments.py          # every CSV and figure (~2 min, deterministic)
python scripts/build_report.py             # reports/report.pdf, model card, this README
python -m pytest -q                        # 65 tests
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
├── tests/                                            # 65 tests, incl. the four golden regressions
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
| G1 | `pytest -q` — 65 passed: label shuffle, CAPM trap, solver L1 < 1e-3, metric fixtures, accounting, VaR exceptions, no-lookahead, determinism |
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
@software{salari_portfolio_optimization_2026,
  author  = {Salari, Behrokh},
  title   = {Portfolio optimisation under estimation error: a walk-forward, share-accounted study},
  year    = {2026},
  url     = {https://github.com/Behrokhsalarii/portfolio-optimization},
  note    = {Data snapshot 07d490bbcb3b}
}
```

## License

MIT — see [LICENSE](LICENSE). Not investment advice.
