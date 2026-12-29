"""Shared execution path for sampled, optimizer and surrogate-selected proposals."""

from __future__ import annotations

import logging
from time import perf_counter

import numpy as np

from ..interfaces import BaseEvaluator, BaseOptimizer, BaseSearchSpace
from .archive import EvaluationArchive, Record, architecture_id
from .budget import Budget

_LOG = logging.getLogger(__name__)
PENALTY = 1e100


class _EndSolve(Exception):
    """Interrupt a serial optimizer at the callback boundary."""


class SearchRun:
    """Own one archive, one budget and the only path to real evaluations."""

    def __init__(self, space: BaseSearchSpace, evaluator: BaseEvaluator, budget: Budget, seed: int):
        self.space = space
        self.evaluator = evaluator
        self.archive = EvaluationArchive(evaluator.direction)
        self.budget = budget
        self.rng = np.random.default_rng(seed)
        self.training_seed = getattr(evaluator, "seed", None)
        if self.training_seed is None:
            self.training_seed = seed
        self.best_model = None
        self.iteration = 0
        self.runtime = 0.0

    @property
    def termination(self) -> str | None:
        if self.budget.remaining <= 0:
            return "evaluation_budget"
        if self.space.size is not None and len(self.archive) >= self.space.size:
            return "space_exhausted"
        if self.budget.optimizer_exhausted:
            return "optimizer_budget"
        return None

    def _canonical(self, proposal):
        architecture = self.space.canonicalize(proposal)
        self.space.validate(architecture)
        return architecture

    def evaluate(self, architecture) -> Record:
        """Charge once per canonical ID. A failed trial is final for that ID."""
        previous = self.archive.lookup(architecture)
        if previous is not None:
            return previous
        solution = np.asarray(self.space.encode(architecture), dtype=float)
        if solution.shape != (self.space.dimensions,) or not np.all(
            (solution >= 0) & (solution <= 1)
        ):
            raise ValueError("encode() must return a finite unit-cube vector")
        code = architecture_id(architecture)
        # The same architecture/trial gets the same seed across search methods.
        seed = int(
            np.random.SeedSequence([self.training_seed, int(code[:16], 16)]).generate_state(1)[0]
        )
        self.budget.reserve()
        start = perf_counter()
        context = dict(iteration=self.iteration, seed=seed)
        try:
            result = self.evaluator.evaluate(architecture, seed=seed)
            record = self.archive.add(
                architecture, solution, **context, duration=perf_counter() - start, result=result
            )
        except Exception as exc:
            _LOG.warning("Evaluation failed for %s at iteration %s: %s", code, self.iteration, exc)
            return self.archive.add(
                architecture,
                solution,
                **context,
                duration=perf_counter() - start,
                error=f"{type(exc).__name__}: {exc}",
            )
        self.budget.successful += 1
        if record is self.archive.best:
            self.best_model = result.model
        return record

    def sample(self, count: int) -> None:
        """Bound rejection sampling even for an unknown or exhausted domain."""
        target = min(count, self.budget.remaining)
        misses = 0
        while target and misses < 128 and self.termination is None:
            misses += 1
            try:
                draws = self.space.sample(1, self.rng)
                if not len(draws):
                    break
                architecture = self._canonical(draws[0])
            except ValueError:
                continue
            if self.archive.lookup(architecture) is None:
                self.evaluate(architecture)
                target -= 1
                misses = 0

    def solve(self, optimizer: BaseOptimizer, objective, call_limit: int, *, stop=None) -> None:
        """Enforce hard limits even inside the first population or a single epoch."""
        start_calls = self.budget.optimizer_calls

        def callback(x):
            if (
                self.termination
                or self.budget.optimizer_calls - start_calls >= call_limit
                or (stop is not None and stop())
            ):
                raise _EndSolve
            self.budget.optimizer_calls += 1
            try:
                architecture = self._canonical(self.space.decode(np.asarray(x).copy()))
            except ValueError:
                return PENALTY
            return objective(architecture)

        try:
            optimizer.minimize(
                callback, dimensions=self.space.dimensions, seed=int(self.rng.integers(2**32))
            )
        except _EndSolve:
            pass

    def conventional(self, optimizer: BaseOptimizer, call_limit: int) -> None:
        """Evaluate every new proposal, returning cached loss on duplicate calls."""

        def objective(architecture):
            record = self.evaluate(architecture)
            return record.fitness if record.status == "success" else PENALTY

        self.solve(optimizer, objective, call_limit)
