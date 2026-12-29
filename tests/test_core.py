import csv
import json

import numpy as np
import pytest
from mealpy.swarm_based.PSO import OriginalPSO

from biosanas.core import Budget, EvaluationArchive, architecture_id
from biosanas.core.engine import SearchRun
from biosanas.interfaces import BaseSearchSpace, Evaluation
from biosanas.optimizers import MealpyAdapter


class IntegerSpace(BaseSearchSpace):
    dimensions = 1

    def __init__(self, size=50):
        self.size = size

    def decode(self, solution):
        return min(int(solution[0] * self.size), self.size - 1)

    def encode(self, architecture):
        return np.array([(architecture + 0.5) / self.size])

    def validate(self, architecture):
        if not 0 <= architecture < self.size:
            raise ValueError("Outside domain")


class Quadratic:
    def __init__(self, direction="min"):
        self.direction = direction
        self.calls = []

    def evaluate(self, architecture, *, seed):
        self.calls.append((architecture, seed))
        return Evaluation(float((architecture - 7) ** 2))


def test_archive_and_budget(tmp_path):
    archive = EvaluationArchive("max")
    for i, value in enumerate([2.0, None, 4.0, 3.0]):
        archive.add(
            i,
            [i / 4],
            iteration=0,
            seed=3,
            duration=1,
            result=Evaluation(value) if value else None,
            error=None if value else "oops",
        )
    assert [r.best_so_far for r in archive] == [2, 2, 4, 4]
    assert archive.best is archive.lookup(2) and architecture_id(1) in archive
    X, y = archive.training_data(IntegerSpace(4))
    assert X.shape == (3, 1)
    np.testing.assert_array_equal(y, [-2, -4, -3])
    with pytest.raises(ValueError, match="already"):
        archive.add(0, [0], iteration=0, seed=0, duration=0, result=Evaluation(1))
    for fmt in ("json", "csv"):
        path = tmp_path / ("results." + fmt)
        archive.export(path)
        with path.open() as f:
            rows = list(csv.DictReader(f)) if fmt == "csv" else json.load(f)
        assert rows[1]["status"] == "failed"
    budget = Budget(1)
    budget.reserve()
    with pytest.raises(RuntimeError):
        budget.reserve()


@pytest.mark.parametrize("direction", ["min", "max"])
def test_conventional_mid_population(direction):
    run = SearchRun(IntegerSpace(), Quadratic(direction), Budget(4), seed=17)
    run.conventional(MealpyAdapter(OriginalPSO, epoch=5, pop_size=20), 100)
    assert run.termination == "evaluation_budget"
    assert len(run.archive) == run.budget.successful == len(run.evaluator.calls) == 4
    assert run.archive.best.score == (min if direction == "min" else max)(
        r.score for r in run.archive
    )
    assert run.budget.surrogate_predictions == 0
    run.evaluate(run.archive.best.architecture)
    assert len(run.evaluator.calls) == 4


def test_sample_exhaustion_and_failures():
    class Failing(Quadratic):
        def evaluate(self, architecture, *, seed):
            if architecture == 0:
                raise RuntimeError("failure")
            return Evaluation(np.nan if architecture == 1 else 3.0)

    run = SearchRun(IntegerSpace(3), Failing(), Budget(9), seed=1)
    run.sample(9)
    assert run.termination == "space_exhausted"
    assert run.budget.attempts == 3 and run.budget.successful == 1
    assert run.archive.best.score == 3 and run.archive.lookup(1).status == "failed"
    assert run.archive.lookup(0).error == "RuntimeError: failure"


class Scripted:
    def __init__(self, codes=(0.1, 0.1, 0.31, 0.56, 0.99, 0.99)):
        self.codes = codes

    def minimize(self, objective, *, dimensions, seed):
        for code in self.codes:
            objective(np.full(dimensions, code))


class Optimistic:
    supports_uncertainty = False

    def __init__(self):
        self.targets = []

    def fit(self, X, y):
        self.targets.append(y.copy())

    def predict(self, X):
        return np.array([-99999.0 - X[0, 0]])


def test_predicted_values_cannot_win_or_train():
    from biosanas import ArchitectureSearch
    from biosanas.acquisitions import PredictedFitness

    surrogate = Optimistic()
    ev = Quadratic("max")
    nas = ArchitectureSearch(
        IntegerSpace(),
        ev,
        optimizer=Scripted(),
        surrogate=surrogate,
        acquisition=PredictedFitness(),
        evaluation_budget=4,
        initial_design_size=2,
        evaluations_per_iteration=1,
        seed=32,
    ).fit()
    report = nas.get_results()
    counts = report["counts"]
    assert counts["attempts"] == counts["successful"] == len(ev.calls) == 4
    assert counts["unique_architectures"] == len(set(a for a, _ in ev.calls)) == 4
    assert counts["optimizer_calls"] == 12
    assert 4 < counts["surrogate_predictions"] == counts["acquisition_evaluations"] < 12
    assert counts["surrogate_fits"] == 2
    for n, y in enumerate(surrogate.targets, 2):
        np.testing.assert_array_equal(y, [-r.score for r in nas.history_[:n]])
    assert nas.best_score_ == max(r.score for r in nas.history_) < 99999
    assert nas.best_architecture_ in {a for a, _ in ev.calls}
    assert [r.iteration for r in nas.history_] == [0, 0, 1, 2]
    assert report["best"]["fitness"] == -nas.best_score_


@pytest.mark.parametrize("mode", ["random", "conventional", "gp", "rf"])
def test_workflows_and_resume(tmp_path, mode):
    from biosanas import ArchitectureSearch
    from biosanas.surrogates import GaussianProcessSurrogate, RandomForestSurrogate

    def create(n):
        options = {}
        if mode != "random":
            options["optimizer"] = OriginalPSO(epoch=2, pop_size=8)
        if mode == "gp":
            options["surrogate"] = GaussianProcessSurrogate()
        elif mode == "rf":
            options["surrogate"] = RandomForestSurrogate(n_estimators=5)
        return ArchitectureSearch(
            IntegerSpace(100),
            Quadratic(),
            evaluation_budget=n,
            initial_design_size=3,
            evaluations_per_iteration=2,
            seed=123,
            **options,
        )

    a, b = create(8).fit(), create(8).fit()
    assert a.evaluator.calls == b.evaluator.calls and len(a.history_) == 8
    assert a.best_score_ == min(r.score for r in a.history_)
    if mode in ("gp", "rf"):
        assert [r.iteration for r in a.history_] == [0, 0, 0, 1, 1, 2, 2, 3]
    checkpoint = tmp_path / "search.pkl"
    if mode != "conventional":
        create(5).fit(checkpoint_path=checkpoint)
        c = ArchitectureSearch.resume(checkpoint, evaluation_budget=8)
        assert a.evaluator.calls == c.evaluator.calls
        assert a.get_results()["counts"] == c.get_results()["counts"]
    else:
        with pytest.raises(ValueError):
            a.save_checkpoint(checkpoint)


def test_cheap_cap_and_oversized_initial():
    from biosanas import ArchitectureSearch
    from biosanas.surrogates import GaussianProcessSurrogate

    for budget, expected in [(2, 2), (10, 4)]:
        nas = ArchitectureSearch(
            IntegerSpace(),
            Quadratic(),
            optimizer=Scripted(),
            surrogate=GaussianProcessSurrogate(),
            evaluation_budget=budget,
            initial_design_size=3,
            optimizer_budget=2,
            evaluations_per_iteration=5,
        ).fit()
        counts = nas.get_results()["counts"]
        assert len(nas.history_) == expected and counts["optimizer_calls"] <= 2
        assert nas.termination_ == ("evaluation_budget" if budget == 2 else "optimizer_budget")
        assert counts["surrogate_predictions"] == (0 if budget == 2 else 1)


@pytest.mark.parametrize("codes", [(), (0.1,) * 200, (-1.0,) * 200])
def test_no_progress(codes):
    from biosanas import ArchitectureSearch

    nas = ArchitectureSearch(
        IntegerSpace(),
        Quadratic(),
        optimizer=Scripted(codes),
        evaluation_budget=8,
        calls_per_iteration=4,
    ).fit()
    assert nas.termination_ == "no_progress"
    assert len(nas.history_) <= 1 and nas.get_results()["counts"]["optimizer_calls"] <= 16


def test_all_fail_or_empty_pool():
    from biosanas import ArchitectureSearch
    from biosanas.surrogates import GaussianProcessSurrogate

    class AlwaysFail(Quadratic):
        def evaluate(self, architecture, *, seed):
            raise RuntimeError("bad")

    for cls in (Quadratic, AlwaysFail):
        nas = ArchitectureSearch(
            IntegerSpace(),
            cls(),
            optimizer=Scripted(()),
            surrogate=GaussianProcessSurrogate(),
            evaluation_budget=4,
            initial_design_size=2,
        ).fit()
        if cls is Quadratic:
            assert nas.termination_ == "no_progress" and len(nas.history_) == 2
        else:
            assert nas.best_score_ is None and nas.best_architecture_ is None
            assert nas.get_results()["counts"]["failed"] == 4
            assert nas.get_results()["counts"]["surrogate_fits"] == 0
            with pytest.raises(RuntimeError):
                nas.predict(None)


def test_incompatible_components_before_evaluation():
    from biosanas import ArchitectureSearch
    from biosanas.acquisitions import PredictedFitness, UpperConfidenceBound
    from biosanas.strategies import MostUncertain
    from biosanas.surrogates import GaussianProcessSurrogate

    ev = Quadratic()
    for options in [
        dict(surrogate=Optimistic()),
        dict(
            surrogate=Optimistic(),
            acquisition=PredictedFitness(),
            selection_strategy=MostUncertain(),
        ),
        dict(surrogate=GaussianProcessSurrogate(), acquisition=UpperConfidenceBound()),
        dict(acquisition=PredictedFitness()),
        dict(evaluation_budget=0),
        dict(evaluations_per_iteration=0),
    ]:
        with pytest.raises(ValueError):
            ArchitectureSearch(IntegerSpace(), ev, optimizer=Scripted(), **options)
    assert not ev.calls


def test_custom_selection_cannot_inject_candidates():
    from biosanas import ArchitectureSearch
    from biosanas.surrogates import GaussianProcessSurrogate

    class InvalidSelection:
        requires_uncertainty = False

        def select(self, candidates, count):
            return ["unknown"]

    ev = Quadratic()
    with pytest.raises(ValueError, match="unique IDs"):
        ArchitectureSearch(
            IntegerSpace(),
            ev,
            optimizer=Scripted(),
            surrogate=GaussianProcessSurrogate(),
            selection_strategy=InvalidSelection(),
            initial_design_size=1,
        ).fit()
    assert len(ev.calls) == 1
