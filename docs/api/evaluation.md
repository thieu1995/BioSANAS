# Evaluation and inference

[API index](README.md) · [Direct training](https://biosanas.readthedocs.io/en/latest/auto_examples/multiclass.html) · [End-to-end classification](https://biosanas.readthedocs.io/en/latest/auto_examples/classification.html)

## TorchEvaluator

[Signature and docstring](https://biosanas.readthedocs.io/en/latest/generated/biosanas.evaluators.TorchEvaluator.html)

Import from `biosanas.evaluators`. One evaluator defines a fixed training
protocol shared by all architectures in a search.

| Option | Allowed values and effect |
| --- | --- |
| `task` | `"classification"` infers binary or multiclass from training labels. `"regression"` expects one numeric target per row. |
| `metric` | One Permetrics objective. Defaults to `AS` for classification or `RMSE` for regression. |
| `reporting_metrics` | Sequence of other metric names. Duplicate names including aliases are rejected. |
| `epochs`, `batch_size` | Positive epoch limit and batch size of at least two. A singleton tail joins the preceding batch for BatchNorm. |
| `learning_rate`, `weight_decay` | Finite positive learning rate and nonnegative weight decay |
| `optimizer` | PyTorch training optimizer name, one of `adam`, `adamw` or `sgd` |
| `loss` | Automatic `bce` for binary logits, `cross_entropy` for multiclass logits or `mse` for regression. Regression also accepts `mae` and `huber`. |
| `patience` | Positive integer enables validation-loss early stopping and restores the best epoch. `None` scores the last epoch. |
| `seed` | Optional base seed for training. Per-architecture search seeds are derived from that base or the search seed. |
| `deterministic` | Request deterministic PyTorch algorithms. False allows performance-oriented operation. |
| `device` | `auto`, `cpu` or a visible CUDA device. Unavailable CUDA requests fail early. |
| `measure_inference` | Include validation forward time, data transfers and output conversion |
| `builder` | A `BaseArchitectureBuilder` creating fresh raw-output PyTorch modules. Defaults to [MLPBuilder](architectures.md#mlpbuilder). |

`prepare(X_train, y_train, X_val, y_val)` returns the evaluator. Both splits
need at least two samples, matching feature counts, finite features and
one-dimensional targets. Labels in validation must have appeared in training.
`requires_data` becomes false after preparation. `config` holds the inferred
task dimensions and `direction` is `min` or `max`.

`evaluate(architecture, *, seed=None)` trains one model and returns `Evaluation`.
A supplied call seed takes precedence. Standalone evaluation defaults to the
configured seed or zero. Account for direct calls outside search separately.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from biosanas.evaluators import TorchEvaluator
from biosanas.search_spaces import Layer, MLP

X, y = load_iris(return_X_y=True)
train, val, y_train, y_val = train_test_split(X, y, random_state=5, stratify=y)
ev = TorchEvaluator(
    "classification",
    "CEL",
    reporting_metrics=["AS", "F1"],
    epochs=3,
    device="cpu",
    measure_inference=True,
)
ev.prepare(train, y_train, val, y_val)
run = ev.evaluate(MLP((Layer(24, "relu", batch_norm=True),)), seed=17)
assert ev.config.output_dim == 3
print(run.score, run.metrics, run.parameters, run.training_seconds)
```

Calling `evaluate` before preparation raises `RuntimeError`. Invalid data or
incompatible loss choices raise `ValueError`. Training and metric exceptions
propagate on direct calls. Inside the engine they produce charged failures
with the corresponding architecture, error and seed.

## Evaluation

[Signature and docstring](https://biosanas.readthedocs.io/en/latest/generated/biosanas.Evaluation.html)

`biosanas.Evaluation(score, metrics={}, model=None, parameters=None, training_seconds=None, inference_seconds=None, epochs=None)`
is a successful real result. Each instance gets its own metrics dictionary.
`score` is the original objective, `metrics` contains only additional scores,
and `model` optionally holds the predictor. Timings use seconds. Custom
evaluators can return `Evaluation(score=...)` alone. Raise an exception for
failed evaluations.

## PermetricsAdapter

[Signature and docstring](https://biosanas.readthedocs.io/en/latest/generated/biosanas.metrics.PermetricsAdapter.html)

`biosanas.metrics.PermetricsAdapter(task, metric, reporting_metrics=())`
validates task compatibility and queries Permetrics for `direction`.
`compute(y_true, outputs)` returns a dictionary containing the objective
and all requested diagnostic metrics in their original units.

| Input | Canonical codes | Direction |
| --- | --- | --- |
| Labels derived by argmax | `AS` accuracy, `BAS` balanced accuracy, `PS` precision, `RS` recall, `F1S` F1, `MCC` Matthews correlation, `CKS` Cohen's kappa | Maximize |
| Labels derived by argmax | `HML` Hamming loss | Minimize |
| Probability matrix | `AUC` ROC area | Maximize |
| Probability matrix | `CEL` cross-entropy, `BSL` Brier loss | Minimize |
| Continuous predictions | `R2` coefficient of determination, `EVS` explained variance | Maximize |
| Continuous predictions | `MAE` mean absolute error, `MSE` mean squared error, `RMSE` root mean squared error, `ME` maximum error, `SMAPE` symmetric mean absolute percentage error | Minimize |

For classification supply integer labels `0..k-1` and probabilities of shape
`(n, k)` even when computing only accuracy. Rows must sum to one. All training
classes must be present for probability metrics. Precision, recall and F1
are macro averaged. Aliases `Accuracy`, `ACC`, `F1`, `ROC-AUC` and `LogLoss`
map to `AS`, `AS`, `F1S`, `AUC` and `CEL`. For regression supply two vectors
of equal length. R2 and EVS require nonconstant targets.

```python
from biosanas.metrics import PermetricsAdapter

scorer = PermetricsAdapter("classification", "CEL", ("AS", "F1"))
indices = run.model.encoder.transform(y_val)
scores = scorer.compute(indices, run.model.predict_proba(val))
assert scores["CEL"] == run.score
assert scores["F1S"] == run.metrics["F1S"]
```

## TorchPredictor

[Signature and docstring](https://biosanas.readthedocs.io/en/latest/generated/biosanas.prediction.TorchPredictor.html)

Get a `biosanas.prediction.TorchPredictor` from `run.model`, `search.best_model_`
or `TorchPredictor.load(path)`. It holds the selected network in evaluation
mode on CPU with its training scaler and optional encoder.

- `predict(X)` returns original labels or a numeric vector of shape `(n,)`.
- `predict_proba(X)` returns `(n, k)` with columns in `classes_` order, including
  both binary classes. Regression raises `TypeError`.
- `evaluate(X, y)` returns all scores without fitting.
- `save(path)` writes a built-in MLP state dictionary and primitive metadata.
  Custom builders must provide their own serialization. `load(path)` restores
  on CPU and rejects unknown format versions.

```python
import numpy as np
from biosanas.prediction import TorchPredictor

run.model.save("iris.pt")
restored = TorchPredictor.load("iris.pt")
np.testing.assert_array_equal(restored.predict(val), run.model.predict(val))
print(restored.classes_, restored.predict_proba(val[:1]))
```
