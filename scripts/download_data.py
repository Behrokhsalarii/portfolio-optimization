#!/usr/bin/env python
"""Freeze a market-data snapshot with provenance (network required; CI never runs this).

Usage
-----
    python scripts/download_data.py --freeze              # create/overwrite snapshot
    python scripts/download_data.py --check               # verify the committed snapshot hash

The output parquet holds adjusted close prices for the 12 universe tickers plus
the benchmark, and the 13-week T-bill yield (``^IRX``, quoted in percent) in its
own column. Adjusted closes are back-adjusted by the vendor, so this file is a
*snapshot of what a vendor served on the download date* - the reason it is
committed, hashed and never re-fetched inside the pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from portfolio_opt.config import load_config
from portfolio_opt.utils import sha256_file, write_json


def fetch(cfg, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    tickers = [*cfg.data.universe, cfg.data.benchmark, cfg.data.rf_ticker]
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=True,
        group_by="column",
    )
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if isinstance(close, pd.Series):
        close = close.to_frame()
    # Canonical order: universe first (exactly as declared), then benchmark, then rf.
    close = close[[*cfg.data.universe, cfg.data.benchmark, cfg.data.rf_ticker]]
    close.index.name = "Date"
    # Last row is frequently the in-progress session with NaN prices; drop empty rows.
    close = close.dropna(how="all")
    return close


def write_data_card(cfg, frame: pd.DataFrame, path: Path, fetched_at: str) -> None:
    digest = sha256_file(path)
    meta = {
        "file": path.name,
        "sha256": digest,
        "downloaded_utc": fetched_at,
        "source": "Yahoo Finance via yfinance (adjusted close, auto_adjust=True)",
        "tickers": [*cfg.data.universe, cfg.data.benchmark, cfg.data.rf_ticker],
        "window": [frame.index.min().date().isoformat(), frame.index.max().date().isoformat()],
        "rows": len(frame),
    }
    write_json(ROOT / "data" / "snapshot_metadata.json", meta)
    card = f"""# Data snapshot

| item | value |
|---|---|
| file | `{path.name}` |
| SHA256 | `{digest}` |
| downloaded (UTC) | {fetched_at} |
| source | Yahoo Finance via `yfinance`, `auto_adjust=True` (split & dividend adjusted close) |
| window | {meta['window'][0]} to {meta['window'][1]} |
| rows | {len(frame)} |
| investable universe | {', '.join(cfg.data.universe)} |
| benchmark | {cfg.data.benchmark} (SPY, buy-and-hold) |
| risk-free proxy | `{cfg.data.rf_ticker}` = 13-week US T-bill discount yield, quoted in percent, converted to a decimal in `data.py` |

## What this snapshot is, and is not

* It is **frozen**. Every number in `reports/` traces to this file's hash (recorded in
  `artifacts/metadata.json`). Re-downloading later would back-adjust history again
  (dividend and split revisions) and silently change results - the failure mode the
  original project had by downloading live inside the notebook.
* It is **not point-in-time**. The universe is twelve large caps that are index members
  *today*, projected back to {meta['window'][0]}. This is survivorship- and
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
"""
    (ROOT / "data" / "README.md").write_text(card)


def verify(cfg) -> int:
    meta_path = ROOT / "data" / "snapshot_metadata.json"
    path = cfg.data_path
    if not meta_path.exists() or not path.exists():
        print("snapshot or metadata missing", file=sys.stderr)
        return 1
    expected = json.loads(meta_path.read_text())["sha256"]
    actual = sha256_file(path)
    status = "OK" if expected == actual else "MISMATCH"
    print(f"{status}: expected {expected[:16]}... actual {actual[:16]}...")
    return 0 if expected == actual else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--freeze", action="store_true", help="download and overwrite the snapshot")
    parser.add_argument("--check", action="store_true", help="verify the committed snapshot hash")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config, root=ROOT)

    if args.check:
        return verify(cfg)
    if not args.freeze:
        parser.error("choose --freeze or --check")

    start = args.start or cfg.data.start
    end = args.end or cfg.data.end
    frame = fetch(cfg, start, end)
    path = cfg.data_path
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, compression="zstd")
    fetched_at = datetime.now(UTC).isoformat(timespec="seconds")
    write_data_card(cfg, frame, path, fetched_at)
    print(f"wrote {path} ({len(frame)} rows, {frame.shape[1]} columns)")
    print(f"sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
