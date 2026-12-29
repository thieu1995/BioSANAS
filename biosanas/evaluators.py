"""Real, serial fitness evaluation on supervised tabular data."""

from __future__ import annotations

import random
from collections.abc import Sequence
from contextlib import contextmanager
from copy import deepcopy
from time import perf_counter

import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_X_y
from torch import nn

from .architectures import MLPBuilder, TaskConfig
from .interfaces import BaseArchitectureBuilder, Evaluation
from .metrics import PermetricsAdapter
from .prediction import TorchPredictor, _features, _outputs

_OPTIMIZERS = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}
_LOSSES = {
    "bce": nn.BCEWithLogitsLoss,
    "cross_entropy": nn.CrossEntropyLoss,
    "mse": nn.MSELoss,
    "mae": nn.L1Loss,
    "huber": nn.HuberLoss,
}


@contextmanager
def _seeded(seed, device, deterministic):
    """Restore caller random streams and deterministic flags, including on errors."""
    py_state, np_state = random.getstate(), np.random.get_state()
    previous = torch.get_deterministic_debug_mode()
    benchmark = torch.backends.cudnn.benchmark
    cuda = device.type == "cuda"
    with torch.random.fork_rng(devices=[device] if cuda else []):
        try:
            random.seed(seed)
            np.random.seed(seed % 2**32)
            torch.random.default_generator.manual_seed(seed)
            if cuda:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            torch.use_deterministic_algorithms(deterministic)
            torch.backends.cudnn.benchmark = not deterministic
            yield
        finally:
            torch.set_deterministic_debug_mode(previous)
            torch.backends.cudnn.benchmark = benchmark
            random.setstate(py_state)
            np.random.set_state(np_state)


class TorchEvaluator:
    """Train one model per call and evaluate the selected weights on validation.

    Parameters
    ----------
    task : {"classification", "regression"}
        Classification infers binary or multiclass from training labels.
    metric : str, optional
        Permetrics validation objective. Defaults to AS for classification
        and RMSE for regression.
    reporting_metrics : sequence of str
        Additional distinct metrics excluded from selection.
    epochs : int
        Maximum number of passes over the training split per attempt.
    batch_size : int
        Mini-batch size of at least two.
    learning_rate : float
        Positive step size for the training optimizer.
    weight_decay : float
        Nonnegative penalty passed to the training optimizer.
    optimizer : {"adam", "adamw", "sgd"}
        PyTorch optimizer for network weights.
    patience : int or None
        Stop after this many epochs without lower validation loss and restore
        the lowest-loss epoch. None evaluates the last epoch.
    loss : str or None
        Automatic BCE with logits, cross entropy or MSE. Regression also
        accepts "mae" and "huber".
    seed : int or None
        Default standalone seed, or override the base evaluation seed in a search.
    deterministic : bool
        Request deterministic PyTorch operations during each attempt.
    device : str
        Use ``"auto"`` for CUDA when available and CPU otherwise. Explicit
        choices include ``"cpu"`` and a visible CUDA device.
    measure_inference : bool
        Record elapsed inference time on the validation split.
    builder : BaseArchitectureBuilder or None
        Creates a module mapping float32 features to a matrix of raw outputs.
    """

    def __init__(
        self,
        task: str,
        metric: str | None = None,
        *,
        reporting_metrics: Sequence[str] = (),
        epochs: int = 20,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        optimizer: str = "adam",
        loss: str | None = None,
        patience: int | None = None,
        seed: int | None = None,
        deterministic: bool = True,
        device: str = "auto",
        measure_inference: bool = False,
        builder: BaseArchitectureBuilder | None = None,
    ):
        if metric is None:
            metric = "AS" if task == "classification" else "RMSE"
        self.metrics = PermetricsAdapter(task, metric, reporting_metrics)
        self.direction = self.metrics.direction
        if type(deterministic) is not bool or type(measure_inference) is not bool:
            raise ValueError("deterministic and measure_inference must be boolean")
        if type(epochs) is not int or epochs < 1 or type(batch_size) is not int or batch_size < 2:
            raise ValueError("epochs must be positive and batch_size must be at least 2")
        if patience is not None and (type(patience) is not int or patience < 1):
            raise ValueError("patience must be a positive integer")
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**63):
            raise ValueError("Invalid evaluation seed")
        if (
            not np.isfinite([learning_rate, weight_decay]).all()
            or learning_rate <= 0
            or weight_decay < 0
        ):
            raise ValueError("Invalid learning rate or weight decay")
        if optimizer.lower() not in _OPTIMIZERS:
            raise ValueError(f"Choose an optimizer from {tuple(_OPTIMIZERS)}")
        losses = ("bce", "cross_entropy") if task == "classification" else ("mse", "mae", "huber")
        if loss is not None and loss not in losses:
            raise ValueError(f"Choose a {task} loss from {losses}")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Choose auto, cpu or a visible CUDA device")
        if self.device.type == "cuda" and (
            not torch.cuda.is_available()
            or (self.device.index is not None and self.device.index >= torch.cuda.device_count())
        ):
            raise ValueError(f"CUDA device {device} is unavailable")
        self.epochs, self.batch_size = epochs, batch_size
        self.learning_rate, self.weight_decay = learning_rate, weight_decay
        self.optimizer, self.loss, self.patience = optimizer.lower(), loss, patience
        self.seed, self.deterministic = seed, deterministic
        self.measure_inference = measure_inference
        self.builder = MLPBuilder() if builder is None else builder

    @property
    def requires_data(self) -> bool:
        """Whether training and validation arrays still need to be supplied."""
        return not hasattr(self, "_train_y")

    def configuration(self) -> dict:
        """Return training settings, excluding data and fitted preprocessing."""
        return {
            "task": self.metrics.task,
            "metric": self.metrics.metric,
            "reporting_metrics": self.metrics.reporting_metrics,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "optimizer": self.optimizer,
            "loss": self.loss,
            "patience": self.patience,
            "seed": self.seed,
            "deterministic": self.deterministic,
            "device": str(self.device),
            "measure_inference": self.measure_inference,
            "builder": type(self.builder).__name__,
            "torch_cuda": torch.version.cuda,
            "hardware": torch.cuda.get_device_name(self.device)
            if self.device.type == "cuda"
            else "cpu",
        }

    def prepare(self, X_train, y_train, X_val, y_val) -> TorchEvaluator:
        """Validate the splits, fit training preprocessing and return this evaluator.

        Pass finite numeric matrices with matching columns and one-dimensional
        targets. Each split needs at least two rows. Validation classes must
        occur in training. Probability metrics need every class in validation.
        """
        X, y = check_X_y(X_train, y_train, dtype=np.float32, ensure_min_samples=2)
        V, t = check_X_y(X_val, y_val, dtype=np.float32, ensure_min_samples=2)
        scaler = StandardScaler().fit(X)
        train_x, val_x = _features(X, scaler), _features(V, scaler)
        encoder = None
        n_classes = 0
        if self.metrics.task == "classification":
            check_classification_targets(y)
            encoder = LabelEncoder().fit(y)
            y, t = encoder.transform(y), encoder.transform(t)
            n_classes = len(encoder.classes_)
            loss = "bce" if n_classes == 2 else "cross_entropy"
            if self.loss is not None and self.loss != loss:
                raise ValueError(f"Use {loss} with {n_classes} classes")
        else:
            loss = self.loss or "mse"
            y, t = y.astype(np.float32), t.astype(float)
            if not np.isfinite(y).all() or not np.isfinite(t.astype(np.float32)).all():
                raise ValueError("Regression targets must be finite float32 values")
        config = TaskConfig(X.shape[1], n_classes)
        self.metrics.check_targets(t, n_classes)
        self.config, self.scaler, self.encoder = config, scaler, encoder
        self._train_x, self._val_x = train_x, val_x
        self._validation_targets = t.copy()
        self._criterion = _LOSSES[loss]()
        dtype = torch.long if n_classes > 2 else torch.float32
        self._train_y, self._val_y = torch.tensor(y, dtype=dtype), torch.tensor(t, dtype=dtype)
        return self

    def _loss(self, logits, targets):
        if logits.shape != (len(targets), self.config.output_dim):
            raise ValueError("Builder must return shape (batch, output_dim)")
        loss = self._criterion(logits if self.config.output_dim > 1 else logits[:, 0], targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training or validation loss")
        return loss

    def _train(self, network):
        optimizer = _OPTIMIZERS[self.optimizer](
            network.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        best, stale, state = float("inf"), 0, None
        for _epoch in range(1, self.epochs + 1):
            network.train()
            batches = list(torch.randperm(len(self._train_y)).split(self.batch_size))
            # BatchNorm cannot train on a singleton. Merge the tail without dropping data.
            if len(batches[-1]) == 1:
                tail = batches.pop()
                batches[-1] = torch.cat((batches[-1], tail))
            for idx in batches:
                optimizer.zero_grad(set_to_none=True)
                logits = network(self._train_x[idx].to(self.device))
                loss = self._loss(logits, self._train_y[idx].to(self.device))
                loss.backward()
                optimizer.step()
            if self.patience is not None:
                network.eval()
                with torch.no_grad():
                    logits = network(self._val_x.to(self.device))
                    current = self._loss(logits, self._val_y.to(self.device)).item()
                if current < best:
                    state, best, stale = deepcopy(network.state_dict()), current, 0
                else:
                    stale += 1
                    if stale >= self.patience:
                        break
        if state is not None:
            network.load_state_dict(state)
        return _epoch

    def evaluate(self, architecture, *, seed: int | None = None) -> Evaluation:
        """Train one fresh model on the prepared splits.

        Returns
        -------
        Evaluation
            Validation score, reporting metrics, selected predictor, parameter
            count, epochs and timings. A standalone call requires ``prepare``.
            Search records exceptions as failed attempts against its budget.
        """
        if self.requires_data:
            raise RuntimeError("Call prepare with train and validation data first")
        if seed is None:
            seed = self.seed or 0
        try:
            with _seeded(seed, self.device, self.deterministic):
                return self._evaluate(architecture)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise

    def _evaluate(self, architecture) -> Evaluation:
        start = perf_counter()
        network = self.builder.build(architecture, self.config).to(self.device, dtype=torch.float32)
        parameters = sum(p.numel() for p in network.parameters() if p.requires_grad)
        epochs = self._train(network)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        training = perf_counter() - start
        network.eval()
        with torch.inference_mode():
            start = perf_counter()
            pred = _outputs(network(self._val_x.to(self.device)), self.config)
            inference = perf_counter() - start
        metrics = self.metrics.compute(self._validation_targets, pred)
        model = TorchPredictor(
            network,
            architecture,
            self.config,
            self.scaler,
            self.encoder,
            self.metrics,
            portable=type(self.builder) is MLPBuilder,
        )
        return Evaluation(
            metrics.pop(self.metrics.metric),
            metrics,
            model,
            parameters,
            training,
            inference if self.measure_inference else None,
            epochs,
        )
