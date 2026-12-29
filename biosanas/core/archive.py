"""An append-only, unique archive of real attempts in execution order."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..interfaces import BaseSearchSpace, Direction


def json_default(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def dumps(value, *, indent=None) -> str:
    return json.dumps(value, default=json_default, sort_keys=True, allow_nan=False, indent=indent)


def architecture_id(architecture: Any) -> str:
    """Stable ID of a canonical, JSON-compatible specification."""
    return hashlib.sha256(dumps(architecture).encode()).hexdigest()


@dataclass(frozen=True)
class Record:
    """Real observation or failed attempt in evaluation order.

    The canonical ``architecture``, its ``identifier`` and unit-cube ``solution``
    refer to the same design. Each attempt records its iteration, seed and
    elapsed duration in seconds. A success stores the original ``score``,
    signed ``fitness`` to minimize and additional ``metrics``. A failure stores
    ``error`` and leaves both objective fields empty. ``best_so_far`` tracks the
    incumbent in original units after this attempt."""

    identifier: str
    solution: tuple[float, ...]
    architecture: Any
    iteration: int
    seed: int
    duration: float
    status: str
    score: float | None
    fitness: float | None
    metrics: dict[str, float]
    best_so_far: float | None
    parameters: int | None = None
    training_seconds: float | None = None
    inference_seconds: float | None = None
    epochs: int | None = None
    error: str | None = None


class EvaluationArchive:
    """Store each architecture once, failures included.

    Set ``direction`` to ``"max"`` to negate scores or ``"min"`` to keep them.
    Iterate over records in insertion order and access ``best`` for the first
    record with the lowest fitness, or ``None`` before any success."""

    def __init__(self, direction: Direction):
        if direction not in ("min", "max"):
            raise ValueError("direction must be 'min' or 'max'")
        self.direction = direction
        self._records: dict[str, Record] = {}
        self.best: Record | None = None

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self):
        return iter(self._records.values())

    def lookup(self, architecture: Any) -> Record | None:
        """Look up a canonical architecture, including any failed evaluation."""
        return self._records.get(architecture_id(architecture))

    def __contains__(self, identifier: str) -> bool:
        return identifier in self._records

    def add(
        self, architecture, solution, *, iteration, seed, duration, result=None, error=None
    ) -> Record:
        """Commit one real evaluation, updating the incumbent only on strict improvement."""
        key = architecture_id(architecture)
        if key in self:
            raise ValueError("Architecture already evaluated")
        if (result is None) == (error is None):
            raise ValueError("Supply either a real evaluation or a failure")
        score = fitness = None
        metrics = {}
        best_score = self.best.score if self.best else None
        improved = False
        if result is not None:
            score = float(result.score)
            metrics = {name: float(value) for name, value in result.metrics.items()}
            if not np.isfinite([score, *metrics.values()]).all():
                raise ValueError("Non-finite evaluation")
            fitness = score if self.direction == "min" else -score
            improved = self.best is None or fitness < self.best.fitness
            if improved:
                best_score = score
        record = Record(
            identifier=key,
            architecture=architecture,
            solution=tuple(map(float, solution)),
            iteration=iteration,
            seed=seed,
            duration=duration,
            score=score,
            fitness=fitness,
            metrics=metrics,
            status="success" if result is not None else "failed",
            best_so_far=best_score,
            error=error,
            parameters=result.parameters if result else None,
            training_seconds=result.training_seconds if result else None,
            inference_seconds=result.inference_seconds if result else None,
            epochs=result.epochs if result else None,
        )
        self._records[key] = record
        if improved:
            self.best = record
        return record

    def training_data(self, space: BaseSearchSpace) -> tuple[np.ndarray, np.ndarray]:
        """Return a feature matrix and a one-dimensional vector of signed losses.

        Each row represents one successful attempt. Raise ``ValueError`` if
        no attempts succeeded or the space produces invalid features.
        """
        observations = [record for record in self if record.status == "success"]
        if not observations:
            raise ValueError("No successful evaluations")
        X = np.stack([space.features(r.architecture) for r in observations])
        if X.ndim != 2 or not np.isfinite(X).all():
            raise ValueError("Surrogate features must be finite vectors of equal length")
        return X, np.array([r.fitness for r in observations])

    def export(self, path: str | Path) -> None:
        """Export history to JSON or CSV with JSON cells for nested values."""
        path = Path(path)
        if path.suffix == ".json":
            path.write_text(dumps(list(self), indent=2), encoding="utf-8")
        elif path.suffix == ".csv":
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=Record.__dataclass_fields__)
                writer.writeheader()
                for record in self:
                    row = asdict(record)
                    for key in ("architecture", "solution", "metrics"):
                        row[key] = dumps(row[key])
                    writer.writerow(row)
        else:
            raise ValueError("Expected a .json or .csv file")
