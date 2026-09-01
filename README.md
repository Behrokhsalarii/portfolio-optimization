# Modern Portfolio Optimization

Efficient Frontier construction, Sharpe ratio maximization, and risk analytics for a multi-asset equity portfolio, implemented from first principles and cross-validated against an industry-standard optimization library.

## Overview

This project implements Modern Portfolio Theory (Markowitz mean-variance optimization) end-to-end: from raw price data to optimal capital allocation. It combines a from-scratch convex optimization solver with a Monte Carlo simulation layer and a professional portfolio optimization library to validate results, then extends into risk analytics and backtesting.

## Features

- **Exploratory Data Analysis** — normalized price performance, return distributions, correlation structure across the asset universe
- **Risk & Return Estimation** — CAPM-based expected returns and Ledoit-Wolf shrinkage covariance estimation
- **Monte Carlo Simulation** — large-scale random portfolio sampling to visualize the feasible risk-return space
- **Analytical Efficient Frontier** — constrained convex optimization (SLSQP) solving for the Max Sharpe and Minimum Volatility portfolios, plus the Capital Market Line
- **Library Cross-Validation** — independent verification of optimal weights and discrete share allocation
- **Risk Analytics** — historical Value at Risk (VaR) and Conditional VaR (CVaR) at 95% and 99% confidence levels
- **Backtesting** — cumulative performance, drawdown, Sharpe, Sortino, and Calmar ratios versus an equal-weight portfolio and a market benchmark

## Methodology

1. Estimate expected returns and a shrinkage-adjusted covariance matrix from historical price data
2. Simulate a large population of random long-only portfolios to map the feasible region
3. Solve the constrained mean-variance optimization problem analytically to trace the efficient frontier
4. Identify the Maximum Sharpe Ratio and Minimum Volatility portfolios
5. Cross-validate optimal weights using an independent optimization library
6. Convert continuous weights into a discrete share allocation for a given capital base
7. Quantify tail risk via historical VaR and CVaR
8. Backtest the optimized allocations against naive and benchmark strategies

## Tech Stack

- Python 3.11
- `numpy`, `pandas` — data manipulation
- `scipy.optimize` — constrained convex optimization
- `matplotlib`, `seaborn` — visualization
- Portfolio optimization library for cross-validation and discrete allocation

## Project Structure

```
├── Portfolio_Optimization.ipynb   # Main analysis notebook
└── README.md
```

## Key Results

The notebook produces:
- A visual and analytical efficient frontier with the Capital Market Line
- Optimal weight allocations for the Max Sharpe and Min Volatility portfolios
- A discrete share allocation for a target portfolio value
- Full risk and performance metrics (Sharpe, Sortino, Calmar, Max Drawdown, VaR, CVaR)
- Backtested cumulative growth and drawdown comparison against benchmark strategies

## Future Work

- Rolling-window, out-of-sample re-optimization
- Transaction-cost-aware rebalancing
- Factor-based risk models (Fama-French)
- Black-Litterman view incorporation
- Risk parity allocation

## License

MIT
