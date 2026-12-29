# Your first architecture search

[Guide](README.md) · [API](api/README.md) · [Complete binary example](https://biosanas.readthedocs.io/en/latest/auto_examples/classification.html)

Work through these blocks in order in one Python session. We will train a
three-class classifier in six attempts, check which architecture won and use
the same model again. Start with `python -m pip install biosanas==0.1.0` or
install a checkout with `python -m pip install -e .`.

## 1. Protect the test split

Features must be a finite numeric matrix of shape `(n_samples, n_features)`.
Targets are a vector with one entry per row. For your own table, remove the
target column from `X`. Fit any imputer, feature selector or categorical encoder
on the training rows only. BioSANAS standardizes numeric features internally.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

iris = load_iris()
X, y = iris.data, iris.target_names[iris.target]
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=3)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=4
)
assert (len(X_train), len(X_val), len(X_test)) == (90, 30, 30)
```

A stratified split helps preserve all classes for probability metrics.
For time-dependent or grouped data, choose a split appropriate to that
structure before calling BioSANAS.

## 2. Decide what can vary

```python
import numpy as np
from biosanas.search_spaces import MLPSearchSpace

space = MLPSearchSpace(
    n_hidden_layers=(1, 2),
    hidden_units=(8, 24),
    activations=("relu", "tanh"),
    dropout=(0, 0.25),
    batch_normalization=False,
)
example = space.sample(1, np.random.default_rng(11))[0]
print(example)
assert space.decode(space.encode(example)) == example
```

Sampling previews the search space without spending budget. When a design has
one hidden layer, changing the inactive second slot does not create another
network. Use equal endpoints such as `dropout=(0, 0)` to fix a parameter.

## 3. Choose the score and cost limits

We want good class probabilities. Validation cross-entropy (`CEL`) is minimized.
Accuracy and macro F1 are separate diagnostics. Labels are encoded using the
training classes. The evaluator infers three output logits and trains with
cross-entropy. With patience set, early stopping restores the epoch with
lowest validation loss before the final score is computed.

```python
from mealpy.swarm_based.PSO import OriginalPSO
from biosanas import ArchitectureSearch
from biosanas.acquisitions import ExpectedImprovement
from biosanas.evaluators import TorchEvaluator
from biosanas.surrogates import GaussianProcessSurrogate

evaluator = TorchEvaluator(
    "classification",
    "CEL",
    reporting_metrics=("AS", "F1"),
    epochs=5,
    learning_rate=0.01,
    patience=2,
    device="cpu",
)
nas = ArchitectureSearch(
    space,
    evaluator,
    optimizer=OriginalPSO(epoch=2, pop_size=6),
    surrogate=GaussianProcessSurrogate(),
    acquisition=ExpectedImprovement(),
    evaluation_budget=6,
    initial_design_size=3,
    evaluations_per_iteration=2,
    calls_per_iteration=20,
    optimizer_budget=40,
    seed=11,
)
nas.fit(X_train, y_train, X_val, y_val)
```

The six real attempts include the three random designs. If enough unique
candidates are found, the next two batches train two designs and then one.
The solver has a separate cap of 20 callbacks per round and 40 across rounds.
If the initial design consumes the entire budget, there is no surrogate round.

## 4. Read the history before trusting the result

```python
report = nas.get_results()
print(report["termination"], report["counts"])
for attempt, row in enumerate(nas.history_, start=1):
    print(attempt, row.iteration, row.status, row.score, row.best_so_far, row.error)

winner = nas.archive_.best
if winner is None:
    raise RuntimeError("Inspect the failure messages in history")
assert winner.score == min(r.score for r in nas.history_ if r.status == "success")
print(winner.architecture, winner.metrics, winner.parameters)
```

Each row has the actual score. In this example `best_so_far` can only decrease
or stay flat after the first success. With accuracy as the objective it would
increase or stay flat, and `fitness` would be negative accuracy. A failed row
has a seed and error message but no score. The [search reference](api/search.md)
explains all counters and termination reasons.

## 5. Save and score once

```python
from biosanas.prediction import TorchPredictor

nas.export_results("search.json")
nas.export_results("history.csv")
nas.save("winner.pt")
model = TorchPredictor.load("winner.pt")

# Verify the round trip on validation data before evaluating the test split.
np.testing.assert_allclose(model.predict_proba(X_val), nas.predict_proba(X_val))
print(model.classes_, model.predict_proba(X_val[:1]))
print("Test metrics", model.evaluate(X_test, y_test))
```

A `.pt` predictor is for inference. To continue a search, use a separate
[trusted checkpoint](https://biosanas.readthedocs.io/en/latest/auto_examples/checkpoint.html). Do not tune settings on the
test score.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| No successful evaluations | Inspect `record.error`, target types and finite feature values. Reproduce one failing architecture with [direct evaluation](api/evaluation.md#torchevaluator) and count that extra run separately. |
| Probability metrics reject the split | Include each training class in the scoring split or use label metrics when scientifically justified. |
| No surrogate fits | Compare the initial design size with remaining attempts and check for failed runs. |
| `no_progress` or `space_exhausted` | Inspect the number of distinct canonical configurations and the optimizer callback limit. |
| GPU memory error | Reduce widths and batch size. Validation runs on the full scoring matrix, so use CPU if that matrix exceeds device memory. |
| `predict_proba` fails on regression | Use `predict` for one continuous value per row. |
| Accuracy stays flat | Inspect validation CEL and budget curves before choosing a different objective for a new run. |
