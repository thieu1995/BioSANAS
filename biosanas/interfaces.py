"""Extension contracts. Only NumPy is needed by the search-space abstraction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np

Direction = Literal["min", "max"]


class BaseSearchSpace(ABC):
    """Map a fixed-dimensional unit cube to canonical architecture specifications.

    A specification must be JSON-compatible or a dataclass with JSON-compatible
    fields. Invalid decodings and constraint violations raise ValueError.
    """

    dimensions: int
    size: int | None = None

    def sample(self, n_samples: int, rng: np.random.Generator) -> list[Any]:
        """Draw independent specifications with replacement."""
        return [self.decode(x) for x in rng.random((n_samples, self.dimensions))]

    @abstractmethod
    def decode(self, solution: np.ndarray) -> Any:
        """Decode a point in [0, 1] ** dimensions."""

    @abstractmethod
    def encode(self, architecture: Any) -> np.ndarray:
        """Return one representative point for this architecture."""

    @abstractmethod
    def validate(self, architecture: Any) -> None:
        """Raise ValueError for an invalid architecture."""

    def canonicalize(self, architecture: Any) -> Any:
        """Remove redundant choices before hashing, training and evaluation."""
        return architecture

    def features(self, architecture: Any) -> np.ndarray:
        """Return a fixed-length, numeric feature vector for the surrogate."""
        return self.encode(architecture)


class BaseArchitectureBuilder(Protocol):
    """Build an untrained model given a specification and dataset metadata."""

    def build(self, architecture: Any, task_config: Any) -> Any: ...


@dataclass
class Evaluation:
    """Successful real evaluation in original metric units. Raise on failure."""

    score: float
    metrics: dict[str, float] = field(default_factory=dict)
    model: Any = None
    parameters: int | None = None
    training_seconds: float | None = None
    inference_seconds: float | None = None
    epochs: int | None = None


class BaseEvaluator(Protocol):
    """Evaluate a specification once. Optionally implement prepare(*data)."""

    direction: Direction

    def evaluate(self, architecture: Any, *, seed: int) -> Evaluation: ...


class BaseOptimizer(Protocol):
    """Run a fresh serial minimization, forwarding all trials to objective."""

    def minimize(
        self, objective: Callable[[np.ndarray], float], *, dimensions: int, seed: int
    ) -> None: ...


class BaseSurrogate(Protocol):
    """Predict losses. Support return_std=True only when uncertainty is available."""

    supports_uncertainty: bool

    def fit(self, X: np.ndarray, y: np.ndarray) -> BaseSurrogate: ...

    def predict(
        self, X: np.ndarray, *, return_std: bool = False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]: ...


class BaseAcquisition(Protocol):
    """Return a scalar to minimize in the internal loss convention."""

    requires_uncertainty: bool

    def __call__(self, mean: float, std: float | None, best: float) -> float: ...


@dataclass(frozen=True)
class Candidate:
    """Transient model predictions. These are never real evaluation records."""

    identifier: str
    features: np.ndarray
    mean: float
    std: float | None
    acquisition: float


class BaseSelectionStrategy(Protocol):
    """Rank a pool of valid, unseen candidates and return their IDs."""

    requires_uncertainty: bool

    def select(self, candidates: Sequence[Candidate], count: int) -> Sequence[str]: ...
