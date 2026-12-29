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
    fields. Invalid decodings and constraint violations raise ``ValueError``.

    Attributes
    ----------
    dimensions : int
        Fixed number of coordinates passed to the optimizer.
    size : int or None
        Number of distinct canonical designs, if known. The search stops when
        all of them have been attempted, including failures.
    """

    dimensions: int
    size: int | None = None

    def sample(self, n_samples: int, rng: np.random.Generator) -> list[Any]:
        """Draw independent specifications with replacement."""
        return [self.decode(x) for x in rng.random((n_samples, self.dimensions))]

    @abstractmethod
    def decode(self, solution: np.ndarray) -> Any:
        """Decode a vector of length ``dimensions`` with coordinates in [0, 1]."""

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

    def build(self, architecture: Any, task_config: Any) -> Any:
        """Construct fresh weights for the input and output dimensions of this task."""


@dataclass
class Evaluation:
    """Successful real evaluation in original metric units.

    Parameters
    ----------
    score : float
        Finite observed objective. The archive applies the optimization sign.
    metrics : dict
        Other measured scores for reporting only.
    model : optional
        Predictor retained if this attempt wins. May be absent for synthetic tasks.
    parameters : int, optional
        Number of trainable model parameters.
    training_seconds, inference_seconds : float, optional
        Measured times. Omit inference time when timing is disabled.
    epochs : int, optional
        Number of training epochs actually completed."""

    score: float
    metrics: dict[str, float] = field(default_factory=dict)
    model: Any = None
    parameters: int | None = None
    training_seconds: float | None = None
    inference_seconds: float | None = None
    epochs: int | None = None


class BaseEvaluator(Protocol):
    """Evaluate a specification once with a supplied seed.

    Set ``direction`` to ``"min"`` or ``"max"`` for the objective. Implement
    ``prepare(X_train, y_train, X_val, y_val)`` when the evaluator needs data."""

    direction: Direction

    def evaluate(self, architecture: Any, *, seed: int) -> Evaluation:
        """Return an observed score or raise to record a charged failure."""


class BaseOptimizer(Protocol):
    """Run a fresh serial minimization, forwarding all trials to objective."""

    def minimize(
        self, objective: Callable[[np.ndarray], float], *, dimensions: int, seed: int
    ) -> None:
        """Call the objective serially with unit vectors and propagate exceptions."""


class BaseSurrogate(Protocol):
    """Predict losses. Support return_std=True only when uncertainty is available."""

    supports_uncertainty: bool

    def fit(self, X: np.ndarray, y: np.ndarray) -> BaseSurrogate:
        """Fit on rows of features and corresponding successful observed losses."""

    def predict(
        self, X: np.ndarray, *, return_std: bool = False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Return one loss per row and optionally nonnegative standard deviations."""


class BaseAcquisition(Protocol):
    """Return a scalar to minimize in the internal loss convention."""

    requires_uncertainty: bool

    def __call__(self, mean: float, std: float | None, best: float) -> float:
        """Score a predicted loss against the best observed loss.

        The engine passes ``std=None`` when neither acquisition nor selection
        requires uncertainty. Set ``requires_uncertainty=True`` to request it.
        """


@dataclass(frozen=True)
class Candidate:
    """One unseen design with predictions cached for the current batch.

    Parameters
    ----------
    identifier : str
        Canonical ID to return from a selection strategy.
    features : ndarray
        Numeric representation used for surrogate fitting and diversity.
    mean : float
        Predicted loss, negated for maximization metrics.
    std : float or None
        Predictive standard deviation when requested.
    acquisition : float
        Cost minimized by the optimizer. Never used as a training target."""

    identifier: str
    features: np.ndarray
    mean: float
    std: float | None
    acquisition: float


class BaseSelectionStrategy(Protocol):
    """Rank a pool of valid, unseen candidates and return their IDs."""

    requires_uncertainty: bool

    def select(self, candidates: Sequence[Candidate], count: int) -> Sequence[str]:
        """Return at most ``count`` different IDs from the current candidate pool."""
