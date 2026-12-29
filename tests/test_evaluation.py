import random

import numpy as np
import pytest
import torch
from torch import nn

from biosanas.architectures import MLPBuilder, TaskConfig
from biosanas.evaluators import TorchEvaluator
from biosanas.metrics import PermetricsAdapter
from biosanas.prediction import TorchPredictor
from biosanas.search_spaces import MLP, Layer

ARCH = MLP((Layer(8, "relu", 0.2, True), Layer(4, "gelu")))


@pytest.mark.parametrize("classes", [0, 2, 3])
def test_build_train_and_save(tmp_path, classes):
    network = MLPBuilder().build(ARCH, TaskConfig(3, classes))
    assert network(torch.ones(5, 3)).shape == (5, 3 if classes == 3 else 1)
    assert isinstance(network[1], nn.BatchNorm1d)
    assert isinstance(network[3], nn.Dropout)
    X = np.random.default_rng(11).normal(size=(25, 3))
    X[17:] += 2
    if classes:
        y = np.array(["foo", "bar", "baz"])[np.arange(len(X)) % classes]
        kwargs = dict(task="classification", metric="Accuracy", reporting_metrics=["CEL", "AUC"])
    else:
        y = X[:, 1]
        kwargs = dict(task="regression", metric="RMSE", reporting_metrics=["R2"], loss="mae")
    ev = TorchEvaluator(
        **kwargs, epochs=3, batch_size=8, device="cpu", patience=1, measure_inference=True
    )
    ev.prepare(X[:17], y[:17], X[17:], y[17:])
    np.testing.assert_allclose(ev.scaler.mean_, X[:17].mean(0), atol=1e-6)
    rng = torch.random.get_rng_state(), random.getstate(), np.random.get_state()
    a, b = [ev.evaluate(ARCH, seed=345) for _ in range(2)]
    assert torch.equal(rng[0], torch.random.get_rng_state()) and rng[1] == random.getstate()
    np.testing.assert_equal(rng[2], np.random.get_state())
    assert np.isfinite(a.score) and a.score == b.score
    assert a.metrics == b.metrics
    assert a.parameters == sum(p.numel() for p in network.parameters())
    assert a.training_seconds > 0 and a.inference_seconds > 0
    assert 1 <= a.epochs <= 3
    path = tmp_path / "model.pt"
    a.model.save(path)
    predictor = TorchPredictor.load(path)
    np.testing.assert_array_equal(predictor.predict(X), a.model.predict(X))
    assert predictor.evaluate(X[17:], y[17:]) == {ev.metrics.metric: a.score, **a.metrics}
    if classes:
        p = predictor.predict_proba(X)
        assert p.shape == (25, classes)
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
        np.testing.assert_array_equal(predictor.predict(X), np.unique(y)[p.argmax(1)])
    else:
        with pytest.raises(TypeError):
            predictor.predict_proba(X)


def test_permetrics():
    adapter = PermetricsAdapter("classification", "accuracy", ["F1", "AUC", "CEL", "BSL"])
    y = np.array([0, 1, 1, 0])
    p = np.array([[0.9, 0.1], [0.1, 0.9], [0.6, 0.4], [0.8, 0.2]])
    scores = adapter.compute(y, p)
    assert scores["AS"] == 0.75 and scores["AUC"] == 1
    assert scores["CEL"] == pytest.approx(-np.log([0.9, 0.9, 0.4, 0.8]).mean())
    assert adapter.direction == "max"
    assert PermetricsAdapter("classification", "cel").direction == "min"
    reg = PermetricsAdapter("regression", "mae", ["RMSE", "R2"])
    assert reg.direction == "min"
    assert reg.compute(y, y + 1) == {"MAE": 1, "RMSE": 1, "R2": -3}
    with pytest.raises(ValueError):
        PermetricsAdapter("regression", "Accuracy")
    with pytest.raises(ValueError):
        PermetricsAdapter("classification", "AS", ["Accuracy"])
    with pytest.raises(ValueError, match="every training class"):
        adapter.compute(np.zeros(4), p)


def test_data_errors():
    X = np.ones((4, 2))
    with pytest.raises(ValueError):
        TorchEvaluator("classification").prepare(X, [0, 1, 0, 1], X, [1, 2, 1, 2])
    with pytest.raises(ValueError):
        TorchEvaluator("regression").prepare(X, [1, np.nan, 1, 1], X, [1, 2, 1, 2])
    with pytest.raises(ValueError):
        TorchEvaluator("classification", loss="cross_entropy").prepare(
            X, [0, 1, 0, 1], X, [1, 0, 1, 0]
        )


@pytest.mark.parametrize(
    "method,classes", [("random", 0), ("conventional", 2), ("gp", 3), ("rf", 0)]
)
def test_search_end_to_end(tmp_path, method, classes):
    import json

    from mealpy.swarm_based.PSO import OriginalPSO

    from biosanas import ArchitectureSearch
    from biosanas.search_spaces import MLPSearchSpace
    from biosanas.surrogates import GaussianProcessSurrogate, RandomForestSurrogate

    X = np.random.default_rng(9).normal(size=(54, 4))
    y = np.arange(len(X)) % classes if classes else X[:, 0] + X[:, 1]
    evaluator = TorchEvaluator(
        "classification" if classes else "regression",
        reporting_metrics=["CEL"] if classes else ["MAE"],
        device="cpu",
        epochs=2,
        batch_size=8,
    )
    options = {}
    if method != "random":
        options["optimizer"] = OriginalPSO(epoch=1, pop_size=6)
    if method == "gp":
        options["surrogate"] = GaussianProcessSurrogate()
    if method == "rf":
        options["surrogate"] = RandomForestSurrogate(n_estimators=6)
    space = MLPSearchSpace((1, 2), (3, 6))
    nas = ArchitectureSearch(
        space,
        evaluator,
        initial_design_size=2,
        evaluation_budget=5,
        evaluations_per_iteration=2,
        seed=65,
        **options,
    )
    nas.fit(X[:33], y[:33], X[33:45], y[33:45])
    assert len(nas.history_) == 5 and all(r.status == "success" for r in nas.history_)
    assert nas.best_score_ == nas.evaluate(X[33:45], y[33:45])[evaluator.metrics.metric]
    if classes:
        assert nas.predict_proba(X[45:]).shape == (9, classes)
    assert nas.predict(X[45:]).shape == (9,)
    nas.save(tmp_path / "mlp.pt")
    restored = TorchPredictor.load(tmp_path / "mlp.pt")
    np.testing.assert_array_equal(nas.predict(X[45:]), restored.predict(X[45:]))
    nas.export_results(tmp_path / "report.json")
    nas.export_results(tmp_path / "history.csv")
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["best"]["parameters"] > 0
    assert report["configuration"]["method"] == ("assisted" if method in ("gp", "rf") else method)
    assert report["configuration"]["evaluator"]["parameters"]["epochs"] == 2
    assert report["counts"]["attempts"] == 5
    assert report["environment"]["torch"]
    if method == "gp":
        nas.save_checkpoint(tmp_path / "saved.pkl")
        resumed = ArchitectureSearch.resume(tmp_path / "saved.pkl", evaluation_budget=6)
        assert len(resumed.history_) == 6 and resumed.history_[:5] == nas.history_


def test_inactive_mlp_duplicate_and_cuda_failure(monkeypatch):
    from biosanas import ArchitectureSearch
    from biosanas.search_spaces import MLPSearchSpace

    class Constant:
        def minimize(self, objective, *, dimensions, seed):
            for v in [0, 1] * 5:
                x = np.full(dimensions, v)
                x[:5] = 0
                objective(x)

    class Broken:
        def build(self, architecture, task_config):
            raise torch.cuda.OutOfMemoryError("synthetic OOM")

    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(1))
    ev = TorchEvaluator("regression", builder=Broken(), epochs=1, device="cpu")
    x = np.ones((4, 2))
    nas = ArchitectureSearch(MLPSearchSpace(), ev, optimizer=Constant(), evaluation_budget=4).fit(
        x, x[:, 0], x, x[:, 0]
    )
    assert len(calls) == len(nas.history_) == 1
    assert "synthetic OOM" in nas.history_[0].error
    assert nas.get_results()["counts"]["failed"] == 1
