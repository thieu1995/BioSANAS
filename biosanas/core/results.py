"""Configuration and environment snapshots without training data or model objects."""

from __future__ import annotations

import json
import platform
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version

from .archive import dumps
from .engine import SearchRun


def environment() -> dict:
    """Capture versions without importing an optional execution backend."""
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("biosanas", "numpy", "scipy", "scikit-learn", "mealpy", "permetrics", "torch"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = "not installed"
    return result


def describe(component) -> dict | None:
    """Components can implement configuration() for a reproducible JSON snapshot."""
    if component is None:
        return None
    # A custom dataclass evaluator may hold an entire dataset. Only export
    # settings explicitly selected by the component.
    settings = component.configuration() if hasattr(component, "configuration") else {}
    return {
        "class": f"{type(component).__module__}.{type(component).__qualname__}",
        "parameters": json.loads(json.dumps(settings, default=str, allow_nan=False)),
    }


def report(run: SearchRun, configuration: dict, reason: str, metadata: dict) -> dict:
    """Return a detached JSON-compatible result using actual attempts only."""
    counts = asdict(run.budget)
    counts["unique_architectures"] = len(run.archive)
    counts["failed"] = run.budget.attempts - run.budget.successful
    return json.loads(
        dumps(
            {
                "configuration": configuration,
                "environment": metadata,
                "termination": reason,
                "counts": counts,
                "runtime_seconds": run.runtime,
                "best": run.archive.best,
                "history": list(run.archive),
            }
        )
    )
