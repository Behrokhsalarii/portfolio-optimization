"""Small, dependency-light helpers shared by every module.

Nothing in here knows about finance; keeping it boring is the point. Every
artefact this package writes records enough provenance (data hash, seed,
package versions, git commit) that a reader can reproduce it or at least prove
that it cannot be reproduced.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import platform
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

LOGGER_NAME = "portfolio_opt"

# The full-quarter trading calendar used everywhere. Annualisation factors are
# derived from this constant, never from a magic 252 scattered through the code.
TRADING_DAYS = 252


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a module logger under the package namespace."""
    logger = logging.getLogger(LOGGER_NAME if name is None else f"{LOGGER_NAME}.{name}")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def seed_everything(seed: int) -> np.random.Generator:
    """Return a seeded ``Generator`` (the modern numpy API).

    The legacy global ``np.random.seed`` is deliberately not used: it leaks
    state across modules and made the original notebook's Monte Carlo results
    order-dependent.
    """
    np.random.seed(seed)  # noqa: NPY002 - only for third-party code that still reads global state
    return np.random.default_rng(seed)


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """SHA256 of a file, streamed so large snapshots do not blow up memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now_iso() -> str:
    """Timestamp with an explicit timezone; ambiguous local times are useless in a report."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def package_versions() -> dict[str, str]:
    """Versions of the libraries that determine numerical output."""
    from importlib import metadata

    names = [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "cvxpy",
        "PyPortfolioOpt",
        "pyarrow",
        "matplotlib",
    ]
    versions = {"python": platform.python_version()}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:  # pragma: no cover - optional deps
            versions[name] = "not-installed"
    return versions


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write JSON with sorted keys so two identical runs produce identical bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n")
    return path


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serialisable")


def hash_json(payload: dict[str, Any]) -> str:
    """Stable hash of a JSON-serialisable payload (used for determinism gates)."""
    blob = json.dumps(payload, sort_keys=True, default=_json_default).encode()
    return hashlib.sha256(blob).hexdigest()


@contextmanager
def timer(label: str, logger: logging.Logger | None = None) -> Iterator[dict[str, float]]:
    """Context manager that records wall-clock seconds in a dict."""
    log = logger or get_logger("timing")
    record: dict[str, float] = {}
    start = time.perf_counter()
    try:
        yield record
    finally:
        elapsed = time.perf_counter() - start
        record["seconds"] = elapsed
        log.info("%s finished in %.2fs", label, elapsed)


def timed(func):
    """Decorator form of :func:`timer` that logs to the function's module logger."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        log = get_logger(func.__module__.split(".")[-1])
        with timer(func.__name__, log):
            return func(*args, **kwargs)

    return wrapper


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def format_pct(value: float, digits: int = 2) -> str:
    """Format a decimal fraction as a percentage string for reports."""
    return f"{100.0 * value:.{digits}f}%"
