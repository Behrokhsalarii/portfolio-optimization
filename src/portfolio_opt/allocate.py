"""CLI: weights + dated prices -> a share order you could actually send.

    python -m portfolio_opt.allocate --config config/default.yaml --capital 100000
    python -m portfolio_opt.allocate --as-of 2026-11-30 --capital 250000 --fee-bps 5

Refuses to invent prices: if the requested date is more than a week before the last
session in the frozen snapshot it stops and asks for a live price source, which is
the guard the original notebook lacked when it priced a 2026 order off a
2024-12-31 snapshot.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .allocation import AllocationError, allocate_shares
from .config import load_config
from .data import load_snapshot
from .utils import write_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--capital", type=float, default=None)
    parser.add_argument("--as-of", default=None, help="allocation date (defaults to the snapshot's last session)")
    parser.add_argument("--fee-bps", type=float, default=None)
    parser.add_argument("--lot-size", type=int, default=None)
    parser.add_argument("--cash-buffer", type=float, default=None)
    parser.add_argument("--weights", default=None, help="path to weights.json (defaults to artifacts/weights.json)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, root=Path(args.config).resolve().parent.parent)
    from dataclasses import replace

    allocation_cfg = replace(
        cfg.allocation,
        capital=cfg.allocation.capital if args.capital is None else args.capital,
        fee_bps=cfg.allocation.fee_bps if args.fee_bps is None else args.fee_bps,
        lot_size=cfg.allocation.lot_size if args.lot_size is None else args.lot_size,
        cash_buffer_pct=cfg.allocation.cash_buffer_pct if args.cash_buffer is None else args.cash_buffer,
    )

    data = load_snapshot(cfg)
    weights_path = Path(args.weights) if args.weights else cfg.artifacts_dir / "weights.json"
    if not weights_path.exists():
        print(
            f"weights not found at {weights_path}. Run `python -m portfolio_opt.train` first.",
            file=sys.stderr,
        )
        return 2
    import json

    payload = json.loads(weights_path.read_text())
    import pandas as pd

    weights = pd.Series(payload["weights"]).reindex(data.universe)
    if weights.isna().any():
        print("weights file does not cover the configured universe", file=sys.stderr)
        return 2

    try:
        allocation = allocate_shares(
            data,
            weights,
            allocation_cfg,
            as_of=args.as_of,
            weights_version=payload.get("version"),
        )
    except AllocationError as error:
        print(f"allocation refused: {error}", file=sys.stderr)
        return 3

    frame = allocation.to_frame()
    print(f"\nAllocation as of {allocation.as_of.date()} | capital ${allocation.capital:,.0f} | fees {allocation_cfg.fee_bps}bps")
    print(frame.to_string(float_format=lambda x: f"{x:,.4f}"))
    summary = allocation.summary()
    print("\nSummary")
    for key, value in summary.items():
        print(f"  {key:<26} {value}")
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.reports_dir / f"allocation_{int(allocation.capital)}.csv"
    frame.to_csv(out, float_format="%.10g")
    write_json(cfg.artifacts_dir / "allocation.json", summary)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
