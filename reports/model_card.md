# Model card — regularised maximum-Sharpe allocator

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
| Prices | vendor-adjusted daily closes from the frozen snapshot `07d490bbcb3b692a…` |
| Universe | AAPL, MSFT, GOOGL, AMZN, NVDA, JPM, V, JNJ, PG, XOM, UNH, HD |
| Risk-free | 13-week T-bill discount yield (`^IRX`), mean 2.11% |
| Estimation window | rolling 5 years over 3013 sessions |

## Outputs

Weights (sum to 1, each ≤ 10%), expected annual return and volatility, and a one-day 95% VaR of roughly 1.7–2.0% of portfolio value.

## Performance (out-of-sample, net of 10bps)

| metric | value |
|---|---|
| CAGR | 20.03% |
| Volatility | 20.01% |
| Sharpe (T-bill series) | 0.872 |
| Sortino | 1.250 |
| Max drawdown | -32.25% |
| Information ratio vs SPY | 0.798 |
| Annual turnover | 77% |

Benchmarks on the same calendar and costs: 1/N Sharpe 0.906, SPY Sharpe 0.631.

## Failure modes

1. **Estimation error.** Weights move by an L1 of about 0.18 between bootstrap resamples of the same history, even after regularisation; the naive estimator moves 0.89.
2. **Regime breaks.** Covariance is constant inside each window, so a correlation spike is reflected one window late.
3. **Tail risk.** The Gaussian 99% VaR was rejected out of sample (2.36% breaches against 1% expected). Historical or filtered approaches are required.
4. **Capacity.** Costs are a flat bps assumption with no impact model; at institutional size the measured cost drag understates reality.
5. **Universe bias.** Survivorship inflates every equity curve here, including the benchmark's.

## Ethical and regulatory notes

No personal data is processed. No recommendation is made to buy or sell any security. Backtests on a survivorship-biased universe must not be presented as achievable returns; the report and this card state that caveat next to every number.

## Maintenance

Rebuild with `python scripts/run_experiments.py && python scripts/build_report.py`. Re-downloading the data changes the hash and invalidates every number — a deliberate friction, not an oversight.
