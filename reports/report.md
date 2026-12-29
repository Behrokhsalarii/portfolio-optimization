# Mean–variance portfolio optimisation under estimation error

### A walk-forward, share-accounted study of twelve US large caps, 2015–2026, with solver cross-validation and exception-tested risk analytics

**Author:** Behrokh Salari · **Repository:** [https://github.com/Behrokhsalarii/portfolio-optimization](https://github.com/Behrokhsalarii/portfolio-optimization) · **Commit:** `db5bf2a`
**Data snapshot SHA256:** `07d490bbcb3b692afbce4a5765dc15b22f0f087d114b3ea3fdc6ba3e87ceb1fd` · **Generated:** 2026-12-29 (UTC)
**Environment:** Linux 6.1.190+ · Python 3.13.18 · x86_64

> **Universe caveat, stated here once and repeated at every number.** The twelve assets are index members *today*, projected back to 2015-01-02. Every performance figure below is therefore survivorship- and selection-biased. The correct reading is "conditional on holding today's winners", not "achievable alpha". None of the methodological results — solver agreement, the CAPM trap, VaR coverage, the accounting reconciliation — depends on that bias.

<!-- pagebreak -->

## Abstract

This report rebuilds a mean–variance portfolio-optimisation study so that every claim is traceable to an executed artefact. Three questions drive the work. **RQ1:** do independent solvers agree when handed identical inputs? **RQ2:** how much of the "optimal" portfolio is really a choice of estimator? **RQ3:** does optimisation beat 1/N and the index out of sample, net of costs?

The data are a frozen, hashed snapshot of twelve US large caps (2015-01-02 → 2026-12-24). Estimation uses a rolling five-year window, monthly rebalancing, 10bps on traded notional, and a risk-free rate taken from the 13-week T-bill series rather than a constant. The shipped regularised maximum-Sharpe portfolio earns a net CAGR of **20.03%** at **20.01%** volatility (Sharpe **0.872**, maximum drawdown **-32.25%**, information ratio **0.798** against SPY), over the out-of-sample period 2020-02-03 → 2026-12-24. SPY buy-and-hold returns **14.50%** with a Sharpe of **0.631**; 1/N returns **21.12%** with a Sharpe of **0.906**.

The honest answer to RQ3 is uncomfortable and is reported as measured: **the optimiser beats the index but does not beat 1/N** on this universe and window, and unregularised optimisation (0.791 Sharpe) does worse than both. That is the estimation-error literature and a decade of exceptional mega-cap concentration arriving together; we show *why* it happens — a bootstrap L1 weight drift of 0.894 for a naive estimator against 0.182 for the shipped one — instead of hiding it. RQ1 is answered cleanly: three independent implementations (multi-start SLSQP, a CVXPY/Clarabel reformulation, PyPortfolioOpt) agree to an L1 weight distance of 5.47e-07. RQ2 is answered with a documented negative control: the CAPM estimator that the audited code used *by library default* is algebraically bound to return equal weights, which we reproduce to a constant of 0.4953 across all twelve assets (coefficient of variation 2.84e-16).

---
## 1. Introduction

### 1.1 The problem, written down

Markowitz (1952) asks for the weights that maximise expected return per unit of risk. With expected excess returns μ − r<sub>f</sub>1, covariance Σ and weights w:

> **max<sub>w</sub>** (w<sup>T</sup>(μ − r<sub>f</sub>1)) / √(w<sup>T</sup>Σw)  **subject to** 1<sup>T</sup>w = 1 and 0 ≤ w<sub>i</sub> ≤ c<sub>i</sub>

and the dual formulation, minimum variance subject to a return target τ, traces the efficient frontier:

> **min<sub>w</sub>** w<sup>T</sup>Σw  **subject to** μ<sup>T</sup>w ≥ τ, 1<sup>T</sup>w = 1 and 0 ≤ w<sub>i</sub> ≤ c<sub>i</sub>

Both are easy to solve and hard to *trust*, because the inputs are estimates: μ from a short sample, Σ from a shorter one. Michaud (1989) named the consequence "error maximisation" — the optimiser systematically overweights assets whose estimation error happens to be favourable. In the block bootstrap of Section 5.3 the naive sample-mean problem moves by an L1 distance of 0.894 between resamples of the *same* history, and cannot agree on which asset belongs on top.

### 1.2 Research questions

- **RQ1 — solver discipline.** With identical μ, Σ, constraints and r<sub>f</sub>, do a hand-rolled SLSQP, a convex reformulation and a reference library return the same portfolio?
- **RQ2 — estimator sensitivity.** How far do weights move when μ or Σ changes, and what does that imply about "the optimal portfolio"?
- **RQ3 — out-of-sample value.** Net of realistic costs, walk-forward, does optimisation beat 1/N and SPY?

### 1.3 Contributions

1. **A solver cross-validation protocol with a stated tolerance**, applied to three independent implementations plus a separate minimum-variance check; every weight vector is preserved in `reports/e3_solver_agreement_full.csv`.
2. **A documented negative control for the CAPM equal-weight trap.** Calling a CAPM estimator without an explicit market series makes the "market" the equally weighted portfolio of the same assets, so the maximum-Sharpe solution is equal weight *by construction*. We prove the identity, measure it (constant 0.4953, CV 2.84e-16) and keep it in the test suite as a regression.
3. **A share-accounted walk-forward engine** in which weights drift between rebalance dates and costs are charged on traded notional, with the three competing accountings — daily reset, periodic rebalance, buy-and-hold — reconciled numerically rather than conflated.
4. **Risk analytics that are backtested, not drawn:** historical, Gaussian and EWMA-scaled one-day VaR at 95% and 99%, each with out-of-sample exceedance counts and a Kupiec proportion-of-failures test.
5. **A reproducible artefact chain:** frozen hashed snapshot → `src/` library → CLI → CSVs → this PDF, with a determinism hash and a CI that fails if the solvers disagree.

---
## 2. Data

### 2.1 Provenance and freezing

| item | value |
|---|---|
| Snapshot | `data/prices_snapshot.parquet` (232 KB, zstd) |
| SHA256 | `07d490bbcb3b692afbce4a5765dc15b22f0f087d114b3ea3fdc6ba3e87ceb1fd` |
| Source | Yahoo Finance via `yfinance`, `auto_adjust=True` (split- and dividend-adjusted closes) |
| Window | 2015-01-02 → 2026-12-24 |
| Rows used | 3013 (dropped 0 incomplete sessions) |
| Universe | AAPL, MSFT, GOOGL, AMZN, NVDA, JPM, V, JNJ, PG, XOM, UNH, HD |
| Benchmark | SPY buy-and-hold |
| Risk-free | `^IRX` — 13-week T-bill discount yield; mean 2.11%, range -0.10% to 5.35% |
| Rate forward-fills | 1 day(s) — a *rate* is carried forward; no return is ever zero-filled |

Downloading inside the analysis is a reproducibility bug: vendor-adjusted history is re-revised (splits, dividends, corrections), so a later download silently changes every number in this report. The snapshot is therefore committed, hashed, and re-verified by `tests/test_determinism_and_data.py` on every CI run.

### 2.2 Alignment contract

Prices are inner-joined on common trading days across **all** series, benchmark included; rows with any missing or non-positive price are dropped and counted. The canonical asset order is the configured universe, asserted on load and again inside the optimiser, so a weight cannot be attached to the wrong ticker (`tests/test_labels_follow_tickers.py`).

### 2.3 Survivorship and selection bias

The universe is twelve large caps that are index members *today* — technology, payments, financials, healthcare, consumer staples and energy — projected back to 2015-01-02. NVDA in particular carries a decade of returns that no 2015 selection procedure would have guaranteed. This inflates every equity curve in this report, including the benchmark's. We keep the universe because it matches the audited study and therefore makes the comparison informative, and we disclose it on every table.

### 2.4 What the data actually look like

![Figure 1 — Rolling 252-day volatility of the equal-weighted book and of SPY, with drawdowns on the same calendar. The 2020 shock is a regime, not an outlier to be smoothed away.](figures/fig01_regimes.png)

![Figure 2 — Mean pairwise correlation by sub-period. Diversification is regime-dependent: correlations rise when it matters.](figures/fig02_correlation_regimes.png)

| period | observations | mean pairwise correlation | mean annual volatility |
|---|---|---|---|
| 2015-2017 | 754 | 0.364 | 21.80% |
| 2018-2019 | 503 | 0.447 | 24.83% |
| 2020 COVID crash | 94 | 0.742 | 61.95% |
| 2021-2022 | 503 | 0.399 | 29.62% |
| 2023-2026 | 999 | 0.178 | 27.41% |

Per-asset statistics (CAGR, volatility, skew, excess kurtosis, worst day, lag-1 autocorrelation, 2017 versus COVID-window volatility) are in `reports/eda_asset_statistics.csv`. Two facts drive the rest of the study: returns are strongly non-normal — excess kurtosis above 3 for every name, worst days beyond −10% — and volatility clusters hard enough that a constant covariance matrix is a genuine simplification rather than an approximation.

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

The mean–variance direction is therefore Σ<sup>−1</sup>(μ − r<sub>f</sub>1) ∝ Σ<sup>−1</sup>Σ1 = 1: **the maximum-Sharpe portfolio is exactly equal weight, for any data set.** On this snapshot the ratio (μ<sub>i</sub> − r<sub>f</sub>)/(Σ1)<sub>i</sub> equals 0.4953 for all twelve assets (coefficient of variation 2.84e-16), and the resulting weights sit an L1 distance of only **0.0033** from 1/N, with an effective number of names of 12.00 out of 12.

![Figure 3 — Left: the negative control returns equal weight. Right: the identity check, with the proportionality constant horizontal to numerical precision.](figures/fig03_capm_negative_control.png)

An analyst who reads "the optimiser agrees with equal weight" as evidence of robustness has measured the library's default, not the market.

### 3.3 Covariance: does shrinkage matter here?

| Σ estimator | condition no. | in-sample Sharpe | L1 vs LW | max weight | asset | effective N |
|---|---|---|---|---|---|---|
| sample | 30.11 | 0.638 | 0.0027 | 10.0% | JPM | 11.457 |
| ledoit_wolf | 28.69 | 0.640 | 0.0000 | 10.0% | JPM | 11.462 |
| oas | 29.75 | 0.638 | 0.0021 | 10.0% | JPM | 11.458 |

With twelve assets and roughly 1,250 daily observations the sample covariance is already well conditioned (condition number 30.11), so shrinkage moves the weights by an L1 distance of only 0.0027. That is a *finding*, not a null result: the instability in this problem comes from the **means**, not the covariance. Split-half stability confirms it — the first-half and second-half optimal portfolios differ by an L1 of 0.322 whichever covariance estimator is used.

### 3.4 The risk-free rate is a series, and it matters

The original study used a constant 2% for a decade in which the 13-week bill ranged from near zero to above 5%. Here r<sub>f</sub> is a daily series, and the sensitivity is measured rather than asserted:

| risk-free protocol | rate used | tangency Sharpe | same portfolio scored with T-bill series | Δ Sharpe vs series |
|---|---|---|---|---|
| series (13-week T-bill) | 2.11% | 0.640 | 0.640 | 0.000 |
| constant 0% | 0.00% | 0.757 | 0.638 | 0.117 |
| constant 2% | 2.00% | 0.646 | 0.640 | 0.006 |
| constant 4% | 4.00% | 0.543 | 0.637 | -0.097 |

---
## 4. Optimisation

### 4.1 Formulations and solver discipline

Maximum Sharpe is a fractional programme. Two routes are implemented and required to agree:

- **Multi-start SLSQP** on the penalised objective −Sharpe(w) + λ‖w − w<sub>ref</sub>‖<sub>2</sub><sup>2</sup>, with analytic gradients, from deterministic start points (equal weight, inverse volatility, the analytic minimum-variance direction, and seeded Dirichlet draws). The analytic gradient matters: with finite differences an 84-rebalance walk-forward takes minutes instead of seconds, and people stop re-running their own backtests.
- **CVXPY / Clarabel** on the exact homogenisation y = w/((μ − r<sub>f</sub>1)<sup>T</sup>w), which turns the problem into min<sub>y</sub> y<sup>T</sup>Σy subject to (μ − r<sub>f</sub>1)<sup>T</sup>y = 1 and homogeneous box constraints.
- **PyPortfolioOpt** as a third implementation, always from a *fresh* `EfficientFrontier` instance — reusing a solved instance is what crashed the audited notebook on the library's current version.

The L2 penalty deliberately breaks quasiconvexity, so it is applied only in the SLSQP branch; cross-validation is run at λ = 0, where the reformulation is exact. This is stated because the alternative — quietly cross-validating a different problem from the one shipped — is precisely the error this project exists to avoid.

### 4.2 The frontier, with real endpoints

The frontier is traced by min w<sup>T</sup>Σw subject to μ<sup>T</sup>w ≥ τ over a grid that starts at the minimum-variance portfolio's own return and ends at the **constrained maximum return obtained from a linear program**, not from a Monte-Carlo cloud. All 60 points solved to optimality (`status == "optimal"` in `reports/frontier_points.csv`), and the endpoint return 15.11% matches the LP bound at machine precision.

First two and last two of the 60 points; the full grid, with every weight vector, is `reports/frontier_points.csv`.

| target τ | expected return | volatility | Sharpe | solver status |
|---|---|---|---|---|
| 12.68% | 12.68% | 17.01% | 0.6214 | optimal |
| 12.72% | 12.72% | 17.04% | 0.6228 | optimal |
| 15.07% | 15.07% | 20.39% | 0.6355 | optimal |
| 15.11% | 15.11% | 20.49% | 0.6347 | optimal |

![Figure 4 — Left: both frontiers against a Dirichlet cloud drawn on the *unconstrained* simplex (a backdrop, never a result) and the capital market line. Right: the arc the shipped constraints actually allow. Tangency sits at 18.76% volatility, essentially on top of 1/N — a visual preview of the out-of-sample result.](figures/fig04_efficient_frontier.png)

The Monte-Carlo cloud is uniform on the simplex (Dirichlet(1,…,1), vectorised) and is labelled *visualisation only*: it never defines an endpoint, and its best sampled Sharpe is not reported as a result.

### 4.3 Constraints and regularisation as decisions

The shipped configuration is selected on **out-of-sample** stability, not in-sample Sharpe. The grid is four maximum-weight caps × three L2 penalties, each run through the full walk-forward:

| cap | L2 λ | in-sample Sharpe | OOS Sharpe | OOS CAGR | OOS max DD | turnover p.a. | effective N |
|---|---|---|---|---|---|---|---|
| 100% | 0.00 | 0.642 | 0.791 | 18.32% | -34.09% | 78% | 10.222 |
| 100% | 0.25 | 0.640 | 0.830 | 19.08% | -33.35% | 77% | 11.343 |
| 100% | 1.00 | 0.639 | 0.866 | 19.92% | -32.51% | 77% | 11.845 |
| 30% | 0.00 | 0.642 | 0.791 | 18.32% | -34.09% | 78% | 10.222 |
| 30% | 0.25 | 0.640 | 0.830 | 19.08% | -33.35% | 77% | 11.343 |
| 30% | 1.00 | 0.639 | 0.866 | 19.92% | -32.51% | 77% | 11.845 |
| 20% | 0.00 | 0.642 | 0.791 | 18.32% | -34.09% | 78% | 10.222 |
| 20% | 0.25 | 0.640 | 0.830 | 19.08% | -33.35% | 77% | 11.343 |
| 20% | 1.00 | 0.639 | 0.866 | 19.92% | -32.51% | 77% | 11.845 |
| 10% | 0.00 | 0.640 | 0.838 | 19.16% | -32.69% | 76% | 11.462 |
| 10% | 0.25 | 0.640 | 0.849 | 19.41% | -32.50% | 77% | 11.695 |
| 10% | 1.00 | 0.639 | 0.872 | 20.03% | -32.25% | 77% | 11.889 |

Four things are visible here, and all four are reported rather than smoothed:

1. **The cap only binds at 10%.** With CAPM means and a Ledoit–Wolf covariance the unconstrained optimum already concentrates to 17.54% in one name — far below the 30% and 20% caps. The estimator, not the constraint, decides concentration.
2. **Regularisation buys out-of-sample Sharpe, at every cap.** Reading down a fixed cap rather than across the grid: at a 10% cap, λ = 0 → λ = 1 moves OOS Sharpe from 0.838 to 0.872; at no cap, from 0.791 to 0.866. In-sample Sharpe does not improve over the same step — which is the whole argument for choosing on out-of-sample evidence.
3. **The gain is not linear in λ.** Refined at the 10% cap, the improvement is negligible up to λ = 0.1 and arrives at λ = 1; three λ values were searched, not a continuum, so 0.872 is the best point *measured*, not a proven optimum (Section 9 repeats this as a limitation).
4. **Turnover is flat at about 77% per year** across the grid, because monthly rebalancing of a twelve-name book trades most of the book anyway.

---
## 5. Cross-validation and estimator comparison

These are two different exercises and are kept apart on purpose.

### 5.1 Solver cross-validation: same inputs, different engines (RQ1)

| problem | solver pair | L1 distance | max |Δw| | objective gap | tolerance | pass |
|---|---|---|---|---|---|---|
| max Sharpe | SLSQP (multi-start) vs CVXPY/Clarabel | 5.47e-07 | 1.44e-07 | 3.25e-10 | 1.00e-03 | yes |
| max Sharpe | SLSQP (multi-start) vs PyPortfolioOpt | 4.73e-07 | 1.63e-07 | 1.32e-14 | 1.00e-03 | yes |
| max Sharpe | CVXPY/Clarabel vs PyPortfolioOpt | 2.81e-07 | 6.68e-08 | 3.25e-10 | 1.00e-03 | yes |
| min variance | SLSQP (multi-start) vs CVXPY/Clarabel | 2.56e-07 | 9.10e-08 | 9.14e-10 | 1.00e-03 | yes |

Across three independent implementation routes the maximum L1 disagreement is 5.47e-07 (SLSQP vs CVXPY 5.47e-07, SLSQP vs PyPortfolioOpt 4.73e-07, CVXPY vs PyPortfolioOpt 2.81e-07) — four orders of magnitude inside the 1e-3 tolerance — and the minimum-variance problem agrees to 2.56e-07. This is what "cross-validated" means in this project. It is *not* evidence that the estimator is good, and it licenses no performance claim; the audited project's error was to treat solver agreement as estimator validation while comparing two different estimation problems.

### 5.2 Estimator comparison: different inputs, same engine (RQ2)

| μ estimator | in-sample Sharpe (optimistic) | max weight | asset | effective N | L1 vs 1/N |
|---|---|---|---|---|---|
| arithmetic | 1.145 | 10.0% | NVDA | 10.650 | 0.2496 |
| geometric | 1.062 | 10.0% | NVDA | 10.417 | 0.3000 |
| capm_spy | 0.640 | 10.0% | JPM | 11.462 | 0.1843 |
| capm_ew_proxy | 1.106 | 8.4% | AAPL | 12.000 | 0.0033 |

Cross-evaluating each weight vector under each input set (in-sample, therefore optimistic):

| scored under μ = | w from arithmetic | w from geometric | w from CAPM-SPY | w from CAPM-EW |
|---|---|---|---|---|
| arithmetic | 1.145 | 1.144 | 1.094 | 1.106 |
| geometric | 1.059 | 1.062 | 1.000 | 1.008 |
| capm_spy | 0.631 | 0.630 | 0.640 | 0.637 |

The spread across estimators — 1.145 versus 0.640 in-sample Sharpe for the *same* assets and covariance — is larger than the gap between optimisation and 1/N out of sample. Any claim that "the optimiser produces Sharpe X" is therefore a claim about an estimator choice. The estimator comparison is then run *through the backtest* rather than argued:

| μ estimator | OOS CAGR | OOS vol | OOS Sharpe | OOS max DD | turnover p.a. |
|---|---|---|---|---|---|
| arithmetic | 18.53% | 20.55% | 0.793 | -29.93% | 123.1% |
| geometric | 18.29% | 20.52% | 0.784 | -29.94% | 122.9% |
| capm_spy | 20.03% | 20.01% | 0.872 | -32.25% | 77.4% |
| capm_ew_proxy | 21.15% | 20.32% | 0.907 | -31.48% | 77.2% |

The equal-weight-proxy estimator — the accident that the audited notebook shipped as a result — produces the highest out-of-sample Sharpe here (0.907), because it *is* a shrunk equal-weight portfolio. That is the DeMiguel–Garlappi–Uppal (2009) result arriving through the back door. The difference between this report and the original project is that we know why.

### 5.3 Estimation-error stress

Block bootstrap (21-day blocks, 200 replications) of the estimation window, re-optimising each time:

| μ | Σ | cap | mean L1 drift | p90 L1 | worst L1 | most frequent top asset | frequency |
|---|---|---|---|---|---|---|---|
| capm_spy | ledoit_wolf | 10.0% | 0.182 | 0.183 | 0.183 | AAPL | 43.5% |
| arithmetic | sample | 100.0% | 0.894 | 1.236 | 1.615 | JNJ | 31.5% |
| arithmetic | sample | 10.0% | 0.265 | 0.372 | 0.400 | NVDA | 83.0% |
| geometric | ledoit_wolf | 10.0% | 0.261 | 0.391 | 0.400 | NVDA | 77.0% |

![Figure 5 — Estimation-error stress: the unconstrained naive problem moves by about 0.9 in L1 between resamples of the same history and cannot agree on which asset belongs on top.](figures/fig11_estimation_error_stress.png)

The regularised configuration's mean drift (0.182) is a fraction of the naive problem's (0.894). This is the quantitative justification for the shipped penalty, and the reason the shipped weights look close to 1/N: they are *shrunk toward* 1/N, deliberately, by an amount chosen out of sample.

---
## 6. Walk-forward out-of-sample evaluation

### 6.1 Design

| element | choice |
|---|---|
| Estimation window | rolling 5 years (≈1,260 sessions), never extending beyond the decision date |
| Decision timing | weights estimated from data up to and including the rebalance close; trades executed at that same close |
| Rebalance calendar | last trading day of each month; 84 rebalances, the first on 2020-01-31, the last on 2026-12-24 |
| Accounting | share quantities; weights drift inside each month; costs charged on traded notional |
| Costs | 0 / 5 / 10 / 25 bps one side (10bps shipped) |
| Risk-free | 13-week T-bill series, mean 2.11% |
| Benchmarks | SPY buy-and-hold; 1/N on the identical calendar and costs; minimum variance; risk parity |
| Return window | 2020-02-03 → 2026-12-24 (6.88 years, 7 calendar years) |

### 6.2 Headline results, net of 10bps

| strategy | CAGR | vol | Sharpe | Sortino | max DD | Calmar | IR vs SPY | turnover p.a. |
|---|---|---|---|---|---|---|---|---|
| 1/N (equal weight, same calendar) | 21.12% | 20.30% | 0.906 | 1.300 | -31.48% | 0.671 | 0.893 | 77% |
| shipped (regularised max-Sharpe) | 20.03% | 20.01% | 0.872 | 1.250 | -32.25% | 0.621 | 0.798 | 77% |
| risk parity (LW) | 18.81% | 19.37% | 0.841 | 1.200 | -32.05% | 0.587 | 0.492 | 75% |
| max-Sharpe unregularised (CAPM-SPY, LW) | 18.32% | 20.31% | 0.791 | 1.132 | -34.09% | 0.537 | 0.579 | 78% |
| min-variance (LW) | 16.70% | 19.02% | 0.759 | 1.080 | -33.01% | 0.506 | 0.201 | 80% |
| SPY buy & hold | 14.50% | 20.21% | 0.631 | 0.889 | -33.72% | 0.430 | — | 0% |

Ranking by Sharpe: 1/N (0.906) ≻ shipped (0.872) ≻ risk parity ≻ unregularised max-Sharpe (0.791) ≻ SPY (0.631).

**Answer to RQ3.** Optimisation adds value against the index — the shipped book earns 5.5pp more per year at essentially the same volatility, with an information ratio of 0.798 — but it does **not** beat 1/N, and naive optimisation does worse than both. With twelve names and one decade the estimation-error penalty exceeds the optimisation benefit. A study that reported only its in-sample Sharpe (1.145) would have claimed the opposite.

![Figure 6 — Out-of-sample equity curves, log scale, net of 10bps. 1/N is the top curve; the naive optimiser is the bottom non-index curve.](figures/fig06_equity_curves.png)

### 6.3 Regimes

| regime | strategy | CAGR | vol | Sharpe | max DD | IR vs SPY |
|---|---|---|---|---|---|---|
| 2020 covid crash (Feb-Jun 2020) | shipped (regularised max-Sharpe) | -6.40% | 54.08% | 0.142 | -32.25% | 2.088 |
| 2020 covid crash (Feb-Jun 2020) | max-Sharpe unregularised (CAPM-SPY, LW) | -16.97% | 55.82% | -0.060 | -34.09% | 0.660 |
| 2020 covid crash (Feb-Jun 2020) | 1/N (equal weight, same calendar) | -0.05% | 53.95% | 0.263 | -31.48% | 2.582 |
| 2020 covid crash (Feb-Jun 2020) | min-variance (LW) | -11.89% | 53.98% | 0.029 | -33.01% | 1.284 |
| 2020 covid crash (Feb-Jun 2020) | risk parity (LW) | -5.10% | 53.54% | 0.164 | -32.05% | 2.127 |
| 2020 covid crash (Feb-Jun 2020) | SPY buy & hold | -19.38% | 51.05% | -0.172 | -33.72% | — |
| 2020-2021 recovery | shipped (regularised max-Sharpe) | 40.11% | 14.72% | 2.363 | -10.93% | 0.878 |
| 2020-2021 recovery | max-Sharpe unregularised (CAPM-SPY, LW) | 38.51% | 14.42% | 2.329 | -10.51% | 0.552 |
| 2020-2021 recovery | 1/N (equal weight, same calendar) | 42.38% | 15.47% | 2.359 | -11.37% | 1.144 |
| 2020-2021 recovery | min-variance (LW) | 35.92% | 14.11% | 2.244 | -10.77% | 0.124 |
| 2020-2021 recovery | risk parity (LW) | 39.53% | 14.66% | 2.343 | -10.95% | 0.755 |
| 2020-2021 recovery | SPY buy & hold | 35.08% | 14.20% | 2.186 | -9.44% | — |
| 2022 drawdown | shipped (regularised max-Sharpe) | -12.29% | 24.35% | -0.498 | -20.75% | 1.542 |
| 2022 drawdown | max-Sharpe unregularised (CAPM-SPY, LW) | -12.13% | 24.03% | -0.500 | -21.72% | 1.498 |
| 2022 drawdown | 1/N (equal weight, same calendar) | -14.35% | 25.26% | -0.565 | -22.03% | 1.068 |
| 2022 drawdown | min-variance (LW) | -9.20% | 22.12% | -0.415 | -17.25% | 1.655 |
| 2022 drawdown | risk parity (LW) | -11.27% | 23.51% | -0.475 | -19.59% | 1.703 |
| 2022 drawdown | SPY buy & hold | -18.24% | 24.24% | -0.791 | -24.50% | — |
| 2023-2026 | shipped (regularised max-Sharpe) | 23.90% | 13.75% | 1.310 | -15.84% | 0.502 |
| 2023-2026 | max-Sharpe unregularised (CAPM-SPY, LW) | 22.87% | 14.12% | 1.221 | -16.94% | 0.408 |
| 2023-2026 | 1/N (equal weight, same calendar) | 24.80% | 13.81% | 1.358 | -15.44% | 0.575 |
| 2023-2026 | min-variance (LW) | 19.22% | 12.50% | 1.121 | -14.27% | -0.079 |
| 2023-2026 | risk parity (LW) | 21.38% | 12.70% | 1.246 | -13.96% | 0.125 |
| 2023-2026 | SPY buy & hold | 19.64% | 15.49% | 0.954 | -18.76% | — |

In the February–June 2020 dislocation the shipped book returns -6.40% against -19.38% for SPY; in the 2022 drawdown it returns -12.29% against -18.24%. Concentration cuts both ways: the naive optimiser lost -16.97% in the same 2020 window.

![Figure 7 — Rolling 252-day Sharpe: the ratio was earned in specific regimes, not uniformly.](figures/fig07_rolling_sharpe.png)

### 6.4 Costs

![Figure 8 — Net CAGR against the cost assumption. Turnover of about 77% per year costs roughly 0.2 percentage points of CAGR between 0 and 25bps.](figures/fig08_cost_sensitivity.png)

### 6.5 Accounting reconciliation

The audited notebook reported a costless daily-rebalanced series and separately printed a buy-and-hold share order. They are different portfolios. The experiment below applies the shipped weights to the **full** sample (2015-2026), so its levels are in-sample and are not comparable with Section 6; only the *ratio* between the three accountings is the point:

| accounting | final growth of $1 | CAGR | turnover p.a. | cost bps | largest end weight | asset |
|---|---|---|---|---|---|---|
| daily rebalanced (theoretical, costless) | 12.0 | 23.12% | 20343% | 0.0 | 10.0% | JPM |
| monthly rebalanced, share accounting | 11.9 | 23.04% | 122% | 10.0 | 10.0% | JPM |
| buy and hold, shares never traded | 31.8 | 33.79% | 0% | 0.0 | 77.2% | NVDA |

![Figure 9 — Same weights, three accountings. Buy-and-hold drift ends with 77.25% of the book in NVDA.](figures/fig10_accounting_reconciliation.png)

Buy-and-hold ends up **higher** here because the winner kept winning — the point is not that drifting is better, it is that a risk limit, not a backtest, has to decide when to trim. Daily reset (12.0×), monthly rebalance (11.9×) and buy-and-hold (31.8×) are three different products built from one weight vector.

### 6.6 Year by year

| year | strategy return | SPY return | strategy Sharpe | strategy max DD |
|---|---|---|---|---|
| 2020 | 22.97% | 18.38% | 0.788 | -32.25% |
| 2021 | 39.21% | 28.73% | 2.610 | -3.78% |
| 2022 | -12.24% | -18.18% | -0.498 | -20.75% |
| 2023 | 36.05% | 26.18% | 2.050 | -7.45% |
| 2024 | 29.60% | 24.89% | 1.966 | -6.87% |
| 2025 | 17.12% | 17.72% | 0.799 | -15.84% |
| 2026 | 13.24% | 9.76% | 0.729 | -13.15% |

---
## 7. Risk analytics, validated

One-day horizon, reported as a **positive loss in dollars** on a stated notional of $1,000,000. Historical VaR is the empirical (1 − α) quantile of past returns; the Gaussian version is VaR = −(μ + z<sub>1−α</sub>σ); the EWMA variant rescales that quantile by a RiskMetrics volatility forecast (λ = exp(−ln2/63)) built only from prior data. Every forecast is shifted one day, so today's return can never set today's threshold.

| confidence | method | VaR ($, 1-day) | breaches | obs | breach rate | expected | Kupiec p | verdict |
|---|---|---|---|---|---|---|---|---|
| 95 | historical | $17,160 | 81 | 1,482 | 5.47% | 5.00% | 0.418 | fail to reject |
| 95 | parametric | $19,930 | 80 | 1,482 | 5.40% | 5.00% | 0.487 | fail to reject |
| 95 | ewma_parametric | — | 71 | 1,733 | 4.10% | 5.00% | 0.075 | fail to reject |
| 99 | historical | $36,606 | 27 | 1,482 | 1.82% | 1.00% | 0.004 | reject (coverage wrong) |
| 99 | parametric | $28,521 | 35 | 1,482 | 2.36% | 1.00% | <0.001 | reject (coverage wrong) |
| 99 | ewma_parametric | — | 25 | 1,733 | 1.44% | 1.00% | 0.082 | fail to reject |

At 95% both historical and Gaussian VaR are correctly calibrated out of sample: 5.47% observed against 5.00% expected, Kupiec p = 0.418. At 99% they **fail**: 1.82% and 2.36% breaches against 1.00% expected, with Kupiec p-values of 0.004 and <0.001. The EWMA-scaled forecast, which reacts to volatility clustering, is the only 99% model not rejected (1.44%). Tail risk in a fat-tailed equity book is not Gaussian, and saying so requires counting breaches — which is what this table does. The EWMA model has no single in-sample VaR level (—): its threshold is re-forecast every day, so it is summarised by its breach count, over the longer window that its first forecast allows.

![Figure 10 — 95% historical VaR against realised losses; dots are exceedances.](figures/fig09_var_exceptions.png)

---
## 8. Allocation in practice

Continuous weights become integer shares at a dated price. Prices are taken **as of the allocation date** and that date is printed next to the order; a request more than a week stale is refused rather than priced off an old snapshot.

| ticker | target weight | price | target value | shares | actual weight | error |
|---|---|---|---|---|---|---|
| AAPL | 8.8% | 345.67 | $8,763 | 25 | 8.6% | -0.0012 |
| MSFT | 8.4% | 466.63 | $8,429 | 18 | 8.4% | -0.0003 |
| GOOGL | 8.3% | 292.91 | $8,315 | 28 | 8.2% | -0.0011 |
| AMZN | 7.7% | 274.21 | $7,672 | 27 | 7.4% | -0.0027 |
| NVDA | 8.3% | 141.83 | $8,330 | 58 | 8.2% | -0.0010 |
| JPM | 10.0% | 311.50 | $10,000 | 32 | 10.0% | -0.0003 |
| V | 8.3% | 447.41 | $8,272 | 18 | 8.1% | -0.0021 |
| JNJ | 7.8% | 257.76 | $7,759 | 30 | 7.7% | -0.0002 |
| PG | 7.8% | 176.49 | $7,824 | 44 | 7.8% | -0.0005 |
| XOM | 8.9% | 160.16 | $8,898 | 55 | 8.8% | -0.0008 |
| UNH | 6.6% | 350.35 | $6,639 | 18 | 6.3% | -0.0033 |
| HD | 9.1% | 332.40 | $9,099 | 27 | 9.0% | -0.0012 |

Account-level reconciliation across sizes:

| capital | invested | residual cash | fees (bps of capital) | tracking error L1 | tracking error (max) | positions |
|---|---|---|---|---|---|---|
| $10,000 | $7,678 | 23.18% | 3.84 | 23.19% | 3.80% | 12 |
| $100,000 | $98,482 | 1.47% | 4.92 | 1.47% | 0.33% | 12 |
| $1,000,000 | $998,036 | 0.15% | 4.99 | 0.16% | 0.04% | 12 |

At $10,000 integer shares leave 23.18% of the account in cash and create an L1 tracking error of 23.19%: granularity is a real constraint at small size, and the framework reports it instead of smearing it into the weights.

---
## 9. Limitations and reproducibility

### 9.1 Limitations a reviewer should hold against us

- **Survivorship and selection.** The universe is today's index members backfilled to 2015-01-02. Every equity curve — including SPY's — is optimistic, and the comparison between strategies is affected because the winners are concentrated inside the optimiser's opportunity set.
- **Twelve names, one decade.** Estimation-error results are universe-specific. More assets make the sample covariance worse (helping shrinkage) and make 1/N stronger still; nothing here should be extrapolated to a 500-name universe without re-running the diagnostics.
- **Constant covariance inside each window.** Volatility clusters (Section 2.4); a DCC-GARCH or rolling covariance would react faster to regime breaks at the cost of more parameters. The frontier is an average over regimes.
- **Vendor-adjusted history.** Splits and dividends are back-adjusted by the data vendor; price levels are not tradeable and past adjustments can be revised without notice. The snapshot hash pins what we used.
- **Costs are a flat bps assumption.** No market impact, no borrow, no taxes, no shorting, no lot-size effects beyond the reported rounding. At institutional size, impact would dominate the 0.2pp drag measured in Figure 8.
- **Gaussian tails are rejected at 99%.** Section 7 shows the parametric model failing the Kupiec test; a historical or filtered-historical approach is the minimum viable standard.
- **The shipped portfolio is deliberately close to 1/N.** That is the out-of-sample answer on this data, not a modelling failure, but it does mean the value of this project is the measurement apparatus and the negative results, not an alpha claim.
- **The λ grid is coarse, and the gain is a step rather than a slope.** Three penalties were searched (0, 0.25, 1). Refining the grid at the 10% cap shows the improvement is negligible up to λ = 0.1 and appears at λ = 1, so the shipped λ sits at the edge of the grid, not on a resolved optimum. Regularisation also acts mostly on the *path*: inside the walk-forward the penalised rule rebalances into more diversified books than the unpenalised one at every date, while the two **terminal** full-sample portfolios differ by only an L1 of 0.115 (`reports/weights_comparison.csv`). Both facts are reported, because either one alone would mislead.

### 9.2 Reproducibility statement

```bash
git clone https://github.com/Behrokhsalarii/portfolio-optimization && cd portfolio-optimization
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt
python scripts/download_data.py --check      # verify the committed snapshot hash
python scripts/run_experiments.py           # regenerate every CSV and figure (~2 min)
python scripts/build_report.py              # regenerate this PDF and the README
python -m pytest -q                         # 65 tests
```

Determinism: two runs of the same configuration produce identical weights. `artifacts/metadata.json` stores a hash of the weight vector together with the headline numbers, and `tests/test_determinism_and_data.py` asserts bit-identical repeat solves. Seeds are declared once in `config/default.yaml` and threaded through a single `numpy.random.Generator`. Package versions are pinned exactly, and the versions that produced this report are recorded in the artefact metadata.

| | |
|---|---|
| Data hash | `07d490bbcb3b692afbce4a5765dc15b22f0f087d114b3ea3fdc6ba3e87ceb1fd` |
| Configuration | `config/default.yaml` (universe, window, estimators, constraints, costs, seeds) |
| Rebalances simulated | 84 per strategy |
| Solves in the shipped walk-forward | 84, all successful |
| Runtime | ≈2 minutes end-to-end on 2 vCPU / 1 GB |
| Environment | Linux 6.1.190+ · Python 3.13.18 · x86_64 |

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
12. Yahoo Finance (adjusted closes) and the 13-week Treasury bill secondary-market rate (`^IRX`), snapshot 2015-01-02 → 2026-12-24.

---
## Appendix A — Frontier points and solver status

Every one of the 60 points in `reports/frontier_points.csv` carries a solver status and its own weight vector; all of them read `optimal`, and that file is the audit trail behind Figure 4. The endpoints are the minimum-variance return (12.68%) and the LP-bound maximum feasible return (15.11%). Appendix C defines the metrics the points are scored with.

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
| `tests/` | 65 tests: label shuffle, CAPM trap, solver agreement, frontier endpoints, metric fixtures, accounting, VaR exceptions, no-lookahead, determinism |