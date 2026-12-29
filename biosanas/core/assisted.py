"""Archive-based model management using independent optimizer runs."""

from __future__ import annotations

from math import isfinite

import numpy as np

from ..interfaces import (
    BaseAcquisition,
    BaseOptimizer,
    BaseSelectionStrategy,
    BaseSurrogate,
    Candidate,
)
from .archive import architecture_id
from .engine import PENALTY, SearchRun


class SurrogateLoop:
    """Fit once, optimize a cheap criterion, then evaluate a unique batch."""

    def __init__(
        self,
        surrogate: BaseSurrogate,
        acquisition: BaseAcquisition,
        selection: BaseSelectionStrategy,
        direction: str,
    ):
        self.surrogate = surrogate
        self.acquisition = acquisition
        self.selection = selection
        self.needs_std = acquisition.requires_uncertainty or selection.requires_uncertainty
        if self.needs_std and not surrogate.supports_uncertainty:
            raise ValueError("Acquisition or selection requires predictive uncertainty")
        if getattr(acquisition, "direction", direction) != direction:
            raise ValueError(
                f"{type(acquisition).__name__} incompatible with {direction} objective"
            )

    def _predict(self, features, best, key, budget):
        budget.surrogate_predictions += 1
        X = features[None, :]
        if self.needs_std:
            means, deviations = self.surrogate.predict(X, return_std=True)
            std = float(np.asarray(deviations).item())
            if not isfinite(std) or std < 0:
                raise ValueError("Invalid surrogate standard deviation")
        else:
            means = self.surrogate.predict(X)
            std = None
        mean = float(np.asarray(means).item())
        if not isfinite(mean):
            raise ValueError("Invalid surrogate prediction")
        budget.acquisition_evaluations += 1
        cost = float(self.acquisition(mean, std, best))
        if not isfinite(cost):
            raise ValueError("Non-finite acquisition value")
        return Candidate(key, features, mean, std, cost)

    def step(self, run: SearchRun, optimizer: BaseOptimizer, call_limit: int, count: int) -> None:
        """Use a fresh prediction cache for each new set of observations."""
        archive, budget, space = run.archive, run.budget, run.space
        if archive.best is None:
            # Failed initial evaluations cannot be used to fit a model.
            run.sample(1)
            return
        X, y = archive.training_data(space)
        budget.surrogate_fits += 1
        self.surrogate.fit(X, y)
        pool = {}
        architectures = {}

        def objective(architecture):
            key = architecture_id(architecture)
            if key in archive:
                return PENALTY
            if key not in pool:
                features = np.asarray(space.features(architecture), dtype=float)
                if features.shape != (X.shape[1],) or not np.isfinite(features).all():
                    raise ValueError("Invalid candidate features")
                pool[key] = self._predict(features, archive.best.fitness, key, budget)
                architectures[key] = architecture
            return pool[key].acquisition

        def complete():
            return space.size is not None and len(archive) + len(pool) >= space.size

        run.solve(optimizer, objective, call_limit, stop=complete)
        if not pool:
            return
        limit = min(count, budget.remaining, len(pool))
        selected = list(self.selection.select(tuple(pool.values()), limit))
        if (
            len(selected) > limit
            or len(set(selected)) != len(selected)
            or any(key not in pool for key in selected)
        ):
            raise ValueError(
                "Selection must return unique IDs from the pool within the batch limit"
            )
        for key in selected:
            run.evaluate(architectures[key])
