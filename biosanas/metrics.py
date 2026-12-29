"""Scalar supervised metrics, delegated to Permetrics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from permetrics import ClassificationMetric, RegressionMetric

_LABELS = {"AS", "BAS", "PS", "RS", "F1S", "MCC", "CKS", "HML"}
_PROBABILITIES = {"AUC", "CEL", "BSL"}
_REGRESSION = {"MAE", "MSE", "RMSE", "R2", "ME", "EVS", "SMAPE"}
_ALIASES = {"ACCURACY": "AS", "ACC": "AS", "F1": "F1S", "ROC-AUC": "AUC", "LOGLOSS": "CEL"}


def _code(name: str) -> str:
    name = name.strip().upper()
    return _ALIASES.get(name, name)


class PermetricsAdapter:
    """Validate an objective and separate reporting metrics before training.

    Parameters
    ----------
    task : {"classification", "regression"}
        Both binary and multiclass problems use classification.
    metric : str
        A supported Permetrics short name or alias.
    reporting_metrics : sequence of str
        Additional metrics in their original units. Classification precision,
        recall and F1 use unweighted macro averaging.
    """

    def __init__(self, task: str, metric: str, reporting_metrics: Sequence[str] = ()):
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'")
        if isinstance(reporting_metrics, str):
            raise TypeError("Pass a sequence of reporting metric names")
        self.task = task
        self.metric = _code(metric)
        self.reporting_metrics = tuple(_code(m) for m in reporting_metrics)
        classification = task == "classification"
        allowed = _LABELS | _PROBABILITIES if classification else _REGRESSION
        backend = ClassificationMetric if classification else RegressionMetric
        names = (self.metric, *self.reporting_metrics)
        if len(names) != len(set(names)):
            raise ValueError("Objective and reporting metrics must be distinct")
        for name in names:
            if name not in allowed or not callable(getattr(backend, name, None)):
                raise ValueError(
                    f"Unsupported {task} metric {name!r}. Choose from {sorted(allowed)}"
                )
        self.direction = backend.get_support(self.metric, verbose=False)["type"]
        if self.direction not in ("min", "max"):
            raise ValueError(f"No optimization direction for {self.metric}")

    def check_targets(self, y: np.ndarray, n_classes: int) -> None:
        """Check prerequisites that can be detected without training a model."""
        names = {self.metric, *self.reporting_metrics}
        if names & _PROBABILITIES and len(np.unique(y)) != n_classes:
            raise ValueError(
                "Probability metrics require every training class in the scoring split"
            )
        if names & {"R2", "EVS"} and np.unique(y).size < 2:
            raise ValueError("R2 and EVS require nonconstant targets")

    def compute(self, y_true: np.ndarray, outputs: np.ndarray) -> dict[str, float]:
        """Score encoded labels and a probability matrix, or two real vectors."""
        y, pred = np.asarray(y_true), np.asarray(outputs)
        if y.ndim != 1 or len(y) < 2 or not np.isfinite(pred).all() or not np.isfinite(y).all():
            raise ValueError("Metrics require finite predictions and at least two finite targets")
        if self.task == "classification":
            if (
                pred.ndim != 2
                or len(pred) != len(y)
                or pred.shape[1] < 2
                or np.any(pred < 0)
                or not np.allclose(pred.sum(1), 1, atol=1e-6)
                or not np.isin(y, np.arange(pred.shape[1])).all()
            ):
                raise ValueError("Expected class indices and a matrix of class probabilities")
            self.check_targets(y, pred.shape[1])
            labels = ClassificationMetric(y, pred.argmax(axis=1))
            probabilities = ClassificationMetric(y, pred.astype(float))
        else:
            if y.shape != pred.shape:
                raise ValueError("Regression requires one prediction per target")
            self.check_targets(y, 0)
            regression = RegressionMetric(y.astype(float), pred.astype(float))

        values = {}
        for name in (self.metric, *self.reporting_metrics):
            if name in _LABELS:
                value = getattr(labels, name)(average="macro")
            elif name in _PROBABILITIES:
                value = getattr(probabilities, name)()
            else:
                value = getattr(regression, name)(force_finite=False)
            values[name] = float(value)
            if not np.isfinite(values[name]):
                raise FloatingPointError(f"Non-finite metric {name}")
        return values
