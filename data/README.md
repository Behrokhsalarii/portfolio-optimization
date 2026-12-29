# Data snapshot

| item | value |
|---|---|
| file | `prices_snapshot.parquet` |
| SHA256 | `07d490bbcb3b692afbce4a5765dc15b22f0f087d114b3ea3fdc6ba3e87ceb1fd` |
| downloaded (UTC) | 2026-12-29T14:04:07+00:00 |
| source | Yahoo Finance via `yfinance`, `auto_adjust=True` (split & dividend adjusted close) |
| window | 2015-01-02 to 2026-12-24 |
| rows | 3013 |
| investable universe | AAPL, MSFT, GOOGL, AMZN, NVDA, JPM, V, JNJ, PG, XOM, UNH, HD |
| benchmark | SPY (SPY, buy-and-hold) |
| risk-free proxy | `^IRX` = 13-week US T-bill discount yield, quoted in percent, converted to a decimal in `data.py` |

## What this snapshot is, and is not

* It is **frozen**. Every number in `reports/` traces to this file's hash (recorded in
  `artifacts/metadata.json`). Re-downloading later would back-adjust history again
  (dividend and split revisions) and silently change results - the failure mode the
  original project had by downloading live inside the notebook.
* It is **not point-in-time**. The universe is twelve large caps that are index members
  *today*, projected back to 2015-01-02. This is survivorship- and
  selection-biased; every table in `reports/` carries that caveat, and the honest
  interpretation is "conditional on picking today's winners", not "achievable alpha".
* Adjusted closes are **total-return-ish but vendor-defined**: Yahoo back-adjusts for
  splits and dividends, so levels are not tradeable prices. `src/portfolio_opt/allocation.py`
  therefore refuses to build a share order from this file without an explicit as-of
  price source.
* The T-bill series has a handful of missing sessions around holidays; `data.py`
  **forward-fills the rate only** (a rate, not a price) and records how many days were
  filled in `meta["rf_days_forward_filled"]`. No return series is ever zero-filled.

## Re-creating it

```bash
python scripts/download_data.py --freeze     # needs network
python scripts/download_data.py --check      # verifies SHA256 against the committed card
```
