"""Inference and portable serialization of evaluated PyTorch models."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.validation import check_array, column_or_1d

from .architectures import MLPBuilder, TaskConfig
from .metrics import PermetricsAdapter
from .search_spaces import MLP, Layer


def _features(X, scaler: StandardScaler) -> torch.Tensor:
    X = check_array(X, dtype=np.float32)
    return torch.from_numpy(np.ascontiguousarray(scaler.transform(X)))


def _outputs(logits: torch.Tensor, task: TaskConfig) -> np.ndarray:
    if logits.ndim != 2 or logits.shape[1] != task.output_dim:
        raise ValueError("Builder must return shape (batch, output_dim)")
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite model output")
    if task.n_classes == 2:
        p = torch.sigmoid(logits)
        logits = torch.cat((1 - p, p), dim=1)
    elif task.n_classes:
        logits = torch.softmax(logits, dim=1)
    else:
        logits = logits[:, 0]
    return logits.cpu().numpy()


class TorchPredictor:
    """Run inference with the evaluated weights and training preprocessing.

    Access the predictor through ``search.best_model_`` or ``TorchPredictor.load``.
    Provide numeric features in the training column order. The CPU predictor
    applies the fitted scaler. For classification, ``classes_`` gives the
    original label for each probability column."""

    def __init__(self, model, architecture, config, scaler, encoder, metrics, *, portable):
        self.network = model.cpu().eval()
        self.architecture = architecture
        self.config = config
        self.scaler = scaler
        self.encoder = encoder
        self.metrics = metrics
        self.portable = portable
        self.classes_ = None if encoder is None else encoder.classes_

    @torch.inference_mode()
    def _infer(self, X) -> np.ndarray:
        return _outputs(self.network(_features(X, self.scaler)), self.config)

    def predict(self, X) -> np.ndarray:
        """Return original class labels or a vector of regression predictions."""
        pred = self._infer(X)
        if self.encoder is not None:
            return self.encoder.inverse_transform(pred.argmax(axis=1))
        return pred

    def predict_proba(self, X) -> np.ndarray:
        """Return one column per entry in ``classes_``, including both binary classes."""
        if self.encoder is None:
            raise TypeError("predict_proba is only available for classification")
        return self._infer(X)

    def evaluate(self, X, y) -> dict[str, float]:
        """Compute all configured metrics on a separate scoring split."""
        y = column_or_1d(y)
        targets = self.encoder.transform(y) if self.encoder is not None else y.astype(float)
        return self.metrics.compute(targets, self._infer(X))

    def save(self, path: str | Path) -> None:
        """Write built-in MLP weights and primitive inference metadata."""
        if not self.portable:
            raise TypeError("Custom builders must provide their own serialization")
        torch.save(
            {
                "format": 1,
                "weights": self.network.state_dict(),
                "layers": [asdict(layer) for layer in self.architecture.layers],
                "config": asdict(self.config),
                "classes": None if self.classes_ is None else self.classes_.tolist(),
                "mean": self.scaler.mean_.tolist(),
                "scale": self.scaler.scale_.tolist(),
                "metric": self.metrics.metric,
                "reporting": self.metrics.reporting_metrics,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> TorchPredictor:
        """Restore a built-in MLP on CPU without retraining."""
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["format"] != 1:
            raise ValueError("Unknown BioSANAS model format")
        config = TaskConfig(**data["config"])
        architecture = MLP(tuple(Layer(**layer) for layer in data["layers"]))
        with torch.random.fork_rng(devices=[]):
            network = MLPBuilder().build(architecture, config).float()
        network.load_state_dict(data["weights"])
        scaler = StandardScaler()
        scaler.mean_, scaler.scale_ = np.array(data["mean"]), np.array(data["scale"])
        scaler.n_features_in_ = config.input_dim
        encoder = None
        if data["classes"] is not None:
            encoder = LabelEncoder()
            encoder.classes_ = np.asarray(data["classes"])
        task = "classification" if encoder is not None else "regression"
        metrics = PermetricsAdapter(task, data["metric"], data["reporting"])
        return cls(network, architecture, config, scaler, encoder, metrics, portable=True)
