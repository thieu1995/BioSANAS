"""Batch selection over cached candidate predictions, with no extra fits."""

from collections.abc import Sequence
from operator import attrgetter

import numpy as np

from .interfaces import Candidate


class AcquisitionSelection:
    """Select the lowest acquisition costs."""

    requires_uncertainty = False

    def select(self, candidates: Sequence[Candidate], count: int) -> list[str]:
        """Return up to ``count`` candidate IDs in ascending acquisition order."""
        return [c.identifier for c in sorted(candidates, key=attrgetter("acquisition"))[:count]]


class BestPredicted:
    """Select the lowest predicted losses, independent of acquisition scores."""

    requires_uncertainty = False

    def select(self, candidates: Sequence[Candidate], count: int) -> list[str]:
        """Return up to ``count`` IDs ordered by increasing predicted loss."""
        return [c.identifier for c in sorted(candidates, key=attrgetter("mean"))[:count]]


class MostUncertain:
    """Select largest predicted standard deviations first."""

    requires_uncertainty = True

    def select(self, candidates: Sequence[Candidate], count: int) -> list[str]:
        """Return up to ``count`` IDs by decreasing spread. All candidates need a std."""
        if any(c.std is None for c in candidates):
            raise ValueError("Uncertainty required for MostUncertain")
        return [
            c.identifier for c in sorted(candidates, key=attrgetter("std"), reverse=True)[:count]
        ]


class DiverseSelection:
    """Start with the best acquisition, then maximize distance to the selected set."""

    requires_uncertainty = False

    def select(self, candidates: Sequence[Candidate], count: int) -> list[str]:
        """Pick up to ``count`` IDs by greedy maximin Euclidean feature distance."""
        if not candidates or count <= 0:
            return []
        pool = sorted(candidates, key=attrgetter("acquisition"))
        X = np.stack([c.features for c in pool])
        distances = np.full(len(pool), np.inf)
        selected = []
        idx = 0
        for _ in range(min(count, len(pool))):
            selected.append(pool[idx].identifier)
            distances = np.minimum(distances, np.linalg.norm(X - X[idx], axis=1))
            distances[idx] = -np.inf
            idx = int(np.argmax(distances))
        return selected
