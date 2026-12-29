#!/usr/bin/env python
"""Run the entire study and write every artefact (CSVs, figures, summary JSON).

    python scripts/run_experiments.py                 # full run (~2-3 min on 2 vCPU)
    python scripts/run_experiments.py --fast           # fewer bootstrap reps, same tables
    python scripts/run_experiments.py --skip-experiments  # train + walk-forward only

The script is deterministic: same config + same snapshot -> identical weights
(``artifacts/metadata.json`` records the determinism hash).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from portfolio_opt.config import load_config
from portfolio_opt.pipeline import run_pipeline
from portfolio_opt.utils import get_logger

logger = get_logger("run_experiments")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--fast", action="store_true", help="reduce bootstrap repetitions")
    parser.add_argument("--skip-experiments", action="store_true", help="train + walk-forward only")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config, root=ROOT)
    start = time.perf_counter()
    output = run_pipeline(
        cfg,
        n_bootstrap_reps=40 if args.fast else None,
        skip_experiments=args.skip_experiments,
    )
    elapsed = time.perf_counter() - start

    print("\n=== Headline (out-of-sample, net of costs) ===")
    headline = output.summary["headline"]
    for label in ("shipped", "equal_weight", "spy", "unregularised"):
        row = headline.get(label, {})
        if row:
            print(
                f"{label:<16} CAGR {100 * row['cagr']:6.2f}% | vol {100 * row['annual_volatility']:5.2f}% | "
                f"Sharpe {row['sharpe']:5.3f} | maxDD {100 * row['max_drawdown']:6.2f}% | "
                f"turnover {100 * row['annual_turnover']:5.1f}%"
            )
    print(f"\nsolver agreement passed: {output.summary['solver_agreement_passed']}")
    print(f"figures: {len(output.figures)} | tables: {len(output.tables)}")
    print(f"total runtime: {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
