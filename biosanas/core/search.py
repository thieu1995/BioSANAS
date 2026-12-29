"""Public architecture-independent search interface."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import TYPE_CHECKING

from ..acquisitions import ExpectedImprovement
from ..interfaces import (
    BaseAcquisition,
    BaseEvaluator,
    BaseSearchSpace,
    BaseSelectionStrategy,
    BaseSurrogate,
)
from ..strategies import AcquisitionSelection
from .archive import EvaluationArchive, Record, dumps
from .assisted import SurrogateLoop
from .budget import Budget, positive
from .engine import SearchRun
from .results import describe, environment, report

if TYPE_CHECKING:
    from ..optimizers import OptimizerSource

_LOG = logging.getLogger(__name__)


class ArchitectureSearch:
    """Run a single-objective search with an independent real evaluation budget.

    Parameters
    ----------
    search_space, evaluator
        Unit-cube encoding and a real evaluation component.
    optimizer : optional
        MEALPY instance, class, factory or BaseOptimizer. Omit for random search.
    surrogate : optional
        Supply with an optimizer to enable the archive-based outer loop.
    acquisition, selection_strategy : optional
        Default to expected improvement and acquisition ranking.
    evaluation_budget : int
        Maximum unique attempts, including failed evaluations and the initial design.
    initial_design_size, evaluations_per_iteration : int
        Random warm-up and maximum batch size in assisted mode.
    optimizer_budget : int or None
        Global cap on optimizer callbacks including duplicates and invalid decodings.
    calls_per_iteration : int
        Additional hard cap for each fresh optimizer solve.
    seed : int
        Controls sampling, optimizer seeds and default per-architecture training seeds.
    """

    def __init__(
        self,
        search_space: BaseSearchSpace,
        evaluator: BaseEvaluator,
        *,
        optimizer: OptimizerSource | None = None,
        surrogate: BaseSurrogate | None = None,
        acquisition: BaseAcquisition | None = None,
        selection_strategy: BaseSelectionStrategy | None = None,
        evaluation_budget: int = 50,
        initial_design_size: int = 5,
        evaluations_per_iteration: int = 1,
        optimizer_budget: int | None = None,
        calls_per_iteration: int = 1000,
        seed: int = 42,
    ):
        if evaluator.direction not in ("min", "max"):
            raise ValueError("evaluator.direction must be 'min' or 'max'")
        positive(search_space.dimensions, "dimensions")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.search_space, self.evaluator, self.seed = search_space, evaluator, seed
        self.evaluation_budget = positive(evaluation_budget, "evaluation_budget")
        self.initial_design_size = positive(initial_design_size, "initial_design_size")
        self.evaluations_per_iteration = positive(
            evaluations_per_iteration, "evaluations_per_iteration"
        )
        self.calls_per_iteration = positive(calls_per_iteration, "calls_per_iteration")
        self.optimizer_budget = (
            None if optimizer_budget is None else positive(optimizer_budget, "optimizer_budget")
        )
        self.optimizer = None
        self.method = "random"
        self._loop = None
        if optimizer is not None:
            from ..optimizers import as_optimizer

            self.optimizer = as_optimizer(optimizer)
            self.method = "conventional"
        if surrogate is not None:
            if self.optimizer is None:
                raise ValueError("Surrogate assistance requires an optimizer")
            self.method = "assisted"
            self._loop = SurrogateLoop(
                surrogate,
                ExpectedImprovement() if acquisition is None else acquisition,
                AcquisitionSelection() if selection_strategy is None else selection_strategy,
                evaluator.direction,
            )
        elif acquisition is not None or selection_strategy is not None:
            raise ValueError("Acquisition and selection require a surrogate")
        if self.optimizer is None and optimizer_budget is not None:
            raise ValueError("Random search does not use an optimizer budget")

    def configuration(self) -> dict:
        """Snapshot the component choices and limits for this experiment."""
        loop = self._loop
        return {
            "method": self.method,
            "seed": self.seed,
            "direction": self.evaluator.direction,
            "evaluation_budget": self.evaluation_budget,
            "optimizer_budget": self.optimizer_budget,
            "calls_per_iteration": self.calls_per_iteration,
            "initial_design_size": self.initial_design_size,
            "evaluations_per_iteration": self.evaluations_per_iteration,
            "search_space": describe(self.search_space),
            "optimizer": describe(self.optimizer),
            "evaluator": describe(self.evaluator),
            "surrogate": describe(loop.surrogate) if loop else None,
            "acquisition": describe(loop.acquisition) if loop else None,
            "selection": describe(loop.selection) if loop else None,
        }

    def fit(
        self,
        X_train=None,
        y_train=None,
        X_val=None,
        y_val=None,
        *,
        checkpoint_path: str | Path | None = None,
    ) -> ArchitectureSearch:
        """Start a new search and replace any previous run on this instance.

        Parameters
        ----------
        X_train, X_val : array-like, optional
            Training and validation feature matrices with matching columns.
        y_train, y_val : array-like, optional
            One target per row. Supply all four arrays together or omit them
            for a self-contained or previously prepared evaluator.
        checkpoint_path : path-like, optional
            Save a trusted local checkpoint at round boundaries for random or
            assisted search. The parent directory must already exist.

        Returns
        -------
        ArchitectureSearch
            This instance with the archive and termination reason. If every
            attempt failed, inspect ``history_`` before requesting a model.
        """
        if checkpoint_path is not None and self.method == "conventional":
            raise ValueError("MEALPY population resumption is unsupported")
        data = (X_train, y_train, X_val, y_val)
        if any(x is not None for x in data):
            if any(x is None for x in data):
                raise ValueError("Supply train and validation features and targets together")
            if not callable(getattr(self.evaluator, "prepare", None)):
                raise TypeError("An evaluator receiving data must implement prepare(*data)")
            self.evaluator.prepare(*data)
        elif getattr(self.evaluator, "requires_data", False):
            raise ValueError("This evaluator needs training and validation data")
        self._configuration = self.configuration()
        self._environment = environment()
        self._run = SearchRun(
            self.search_space,
            self.evaluator,
            Budget(self.evaluation_budget, self.optimizer_budget),
            self.seed,
        )
        self._stalled = 0
        self.termination_ = None
        return self._continue(checkpoint_path)

    def _continue(self, checkpoint_path) -> ArchitectureSearch:
        run = self._run
        while self._stalled < 3 and run.termination is None:
            start = perf_counter()
            before = len(run.archive)
            if self.method == "random":
                run.sample(1)
            elif self.method == "conventional":
                run.conventional(self.optimizer, self.calls_per_iteration)
            elif run.iteration == 0:
                run.sample(self.initial_design_size)
            else:
                self._loop.step(
                    run, self.optimizer, self.calls_per_iteration, self.evaluations_per_iteration
                )
            run.iteration += 1
            self._stalled = self._stalled + 1 if len(run.archive) == before else 0
            run.runtime += perf_counter() - start
            _LOG.info(
                "Search iteration %d completed with %d attempts", run.iteration, len(run.archive)
            )
            if checkpoint_path is not None:
                self.save_checkpoint(checkpoint_path)
        self.termination_ = run.termination or "no_progress"
        return self

    @property
    def archive_(self) -> EvaluationArchive:
        """Archive of actual attempts in this run. Available after calling ``fit``."""
        if not hasattr(self, "_run"):
            raise RuntimeError("Call fit first")
        return self._run.archive

    @property
    def history_(self) -> list[Record]:
        """List all real attempts in evaluation order, including failed ones."""
        return list(self.archive_)

    @property
    def best_architecture_(self):
        """Canonical specification of the best success, or ``None`` if none succeeded."""
        best = self.archive_.best
        return None if best is None else best.architecture

    @property
    def best_score_(self) -> float | None:
        """Winning validation score in the original metric units, or ``None``."""
        best = self.archive_.best
        return None if best is None else best.score

    @property
    def best_model_(self):
        """Winning predictor. Raise ``RuntimeError`` if no model was retained."""
        if self.archive_.best is None or self._run.best_model is None:
            raise RuntimeError("No successful evaluation with a retained model")
        return self._run.best_model

    def predict(self, X):
        """Predict from the best evaluated model without any retraining."""
        return self.best_model_.predict(X)

    def predict_proba(self, X):
        """Return class probabilities in the retained model's class order."""
        return self.best_model_.predict_proba(X)

    def evaluate(self, X, y) -> dict[str, float]:
        """Score a separate split after selection without changing search history."""
        return self.best_model_.evaluate(X, y)

    def save(self, path: str | Path) -> None:
        """Save only the winning predictor using its backend serializer."""
        self.best_model_.save(path)

    def get_results(self) -> dict:
        """Return detached configuration, metadata, counters, incumbent and history."""
        if not hasattr(self, "_run"):
            raise RuntimeError("Call fit first")
        return report(self._run, self._configuration, self.termination_, self._environment)

    def export_results(self, path: str | Path) -> None:
        """Write a complete JSON report or a CSV history."""
        path = Path(path)
        if path.suffix == ".json":
            path.write_text(dumps(self.get_results(), indent=2), encoding="utf-8")
        else:
            self.archive_.export(path)

    def save_checkpoint(self, path: str | Path) -> None:
        """Atomically pickle a trusted local experiment, including training data."""
        if self.method == "conventional" or not hasattr(self, "_run"):
            raise ValueError("Checkpointing requires a started random or assisted search")
        path = Path(path)
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temporary = Path(f.name)
            try:
                pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
                f.flush()
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        temporary.replace(path)

    @classmethod
    def resume(
        cls,
        path: str | Path,
        *,
        evaluation_budget: int | None = None,
        checkpoint_path: str | Path | None = None,
    ) -> ArchitectureSearch:
        """Resume a trusted local pickle at a completed batch.

        Pass the new **total** attempt limit as ``evaluation_budget``. It may
        increase but cannot decrease. Set ``checkpoint_path`` to continue
        writing round snapshots. Loading a pickle can execute arbitrary code,
        so only load checkpoints you trust.
        """
        with Path(path).open("rb") as f:
            search = pickle.load(f)
        if not isinstance(search, cls) or search.method == "conventional":
            raise ValueError("Not a resumable BioSANAS checkpoint")
        if evaluation_budget is not None:
            if positive(evaluation_budget, "evaluation_budget") < search.evaluation_budget:
                raise ValueError("Cannot lower the evaluation budget on resume")
            search.evaluation_budget = search._run.budget.evaluation_budget = evaluation_budget
            search._configuration["evaluation_budget"] = evaluation_budget
        return search._continue(checkpoint_path)
