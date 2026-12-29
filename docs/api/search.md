# Search and results

[API index](README.md) · [Method](../method.md) · [Resume example](https://biosanas.readthedocs.io/en/latest/auto_examples/checkpoint.html)

## ArchitectureSearch

[Signature and docstring](https://biosanas.readthedocs.io/en/latest/generated/biosanas.ArchitectureSearch.html)

`biosanas.ArchitectureSearch` is the public orchestrator. Configure components
before calling `fit`. The keyword-only arguments start after `evaluator`.

| Argument | Type and behavior |
| --- | --- |
| `search_space` | `BaseSearchSpace` defining valid specifications and fixed-length numeric encodings |
| `evaluator` | `BaseEvaluator` returning one actual score per attempted architecture |
| `optimizer` | Omit for random search. Supply a MEALPY instance, class, factory or [adapter](optimization.md#mealpyadapter) for conventional search. |
| `surrogate` | A [regressor](optimization.md) enables assistance. Requires an optimizer. |
| `acquisition` | Cost used inside an assisted solve. Defaults to expected improvement. |
| `selection_strategy` | [Batch selector](selection.md) for unseen proposals. Defaults to acquisition ranking. |
| `evaluation_budget` | Positive integer cap on total attempts, including failures |
| `initial_design_size` | Positive number of random attempts at iteration zero in assisted mode |
| `evaluations_per_iteration` | Positive maximum size of each subsequent assisted batch |
| `optimizer_budget` | Optional positive global cap on optimizer callbacks. Omit for random search. |
| `calls_per_iteration` | Positive maximum callbacks per fresh solve, including rejected and duplicate proposals |
| `seed` | Nonnegative integer controlling sampling, solver seeds and default per-design training seeds |

An incompatible direction or uncertainty requirement raises `ValueError` at
construction. Competing candidates are compared in the evaluator's direction.
A new `fit` creates a new archive.

### fit

`fit(X_train=None, y_train=None, X_val=None, y_val=None, *, checkpoint_path=None)`
returns the fitted search itself. Provide all four arrays for an evaluator with
`prepare`. Omit them for a self-contained or already prepared evaluator. A
checkpoint path must have a writable parent directory and is valid only for
random or assisted searches.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from biosanas import ArchitectureSearch
from biosanas.evaluators import TorchEvaluator
from biosanas.search_spaces import MLPSearchSpace

X, y = load_iris(return_X_y=True)
train, val, y_train, y_val = train_test_split(X, y, random_state=6, stratify=y)
search = ArchitectureSearch(
    MLPSearchSpace((1, 2), (8, 24)),
    TorchEvaluator("classification", epochs=2, device="cpu"),
    evaluation_budget=3,
    seed=12,
)
print(search.configuration()["method"])  # random
search.fit(train, y_train, val, y_val)
assert len(search.history_) == 3
print(search.best_score_, search.best_architecture_)
```

### Fitted attributes

| Attribute | Value |
| --- | --- |
| `method` | `random`, `conventional` or `assisted`, available before fitting |
| `best_score_` | Original validation metric or `None` if all attempts failed |
| `best_architecture_` | Canonical winning specification or `None` |
| `best_model_` | Predictor retained from the best actual evaluation. Raises `RuntimeError` if none exists. |
| `archive_` | Search's `EvaluationArchive` |
| `history_` | List of `Record` objects in attempt order |
| `termination_` | `evaluation_budget`, `optimizer_budget`, `space_exhausted` or `no_progress` |

Three consecutive rounds without new real attempts trigger `no_progress`. This
can happen in a sparse domain even when unexplored points remain.

### Inference and persistence

| Method | Return value and effects |
| --- | --- |
| `predict(X)` | Class labels or a continuous vector, shape `(n,)` |
| `predict_proba(X)` | Classifier probabilities, shape `(n, k)` ordered by `best_model_.classes_` |
| `evaluate(X, y)` | Dictionary of raw metric values. Leaves the budget and history unchanged. |
| `save(path)` | Calls the predictor serializer. Load an MLP with [TorchPredictor.load](evaluation.md#torchpredictor). |
| `configuration()` | Current component names, settings, direction and limits, available before fitting |
| `get_results()` | Detached dictionary containing `configuration`, `environment`, `termination`, `counts`, `runtime_seconds`, `best` and `history` |
| `export_results(path)` | Writes a complete `.json` report or a `.csv` history. Other extensions raise `ValueError`. |
| `save_checkpoint(path)` | Saves data, random state, components and predictor to a pickle for random or assisted runs |
| `ArchitectureSearch.resume(path, *, evaluation_budget=None, checkpoint_path=None)` | Class method returning a continued search. A new real cap may equal or exceed the previous total. |

```python
search.save_checkpoint("round.pkl")
continued = ArchitectureSearch.resume("round.pkl", evaluation_budget=5)
assert continued.history_[:3] == search.history_
assert continued.get_results()["counts"]["attempts"] == 5
continued.export_results("search.json")
continued.export_results("history.csv")
```

Only load trusted checkpoints in a matching environment. Pickle can execute
code. Recovery starts at the last completed round. See [recovery limits](../method.md#results-and-recovery).

## EvaluationArchive

[Signature and docstring](https://biosanas.readthedocs.io/en/latest/generated/biosanas.core.EvaluationArchive.html)

`biosanas.core.EvaluationArchive(direction)` indexes canonical architectures
in insertion order. Choose `"min"` or `"max"`. Prefer reading `search.archive_`
during analysis. Do not add predictions or edit the search's archive.

- `len(archive)` counts unique attempts. Iteration yields real records in order.
- `archive.lookup(architecture)` returns the matching record or `None`.
  `identifier in archive` checks an ID string. `archive.best` is a record or `None`.
- `training_data(space)` returns `(X, y)` with successful features and signed
  losses only. It raises `ValueError` if there are no successes.
- `export(path)` writes history alone as CSV or JSON.
- `add(architecture, solution, *, iteration, seed, duration, result=None, error=None)`
  is for independently collected observations. Provide either an [Evaluation](evaluation.md#evaluation)
  or one failure string. Duplicate IDs and non-finite scores raise `ValueError`.

## architecture_id

[Signature and docstring](https://biosanas.readthedocs.io/en/latest/generated/biosanas.core.architecture_id.html)

`biosanas.core.architecture_id(architecture)` returns a stable digest of a
canonical JSON-compatible specification. Canonicalize custom inputs first.

```python
from biosanas.core import architecture_id

archive = continued.archive_
winner = archive.lookup(continued.best_architecture_)
assert architecture_id(winner.architecture) in archive
features, losses = archive.training_data(continued.search_space)
assert len(losses) == 5
assert min(losses) == -continued.best_score_  # Accuracy is maximized.
```

## Record

[Signature and docstring](https://biosanas.readthedocs.io/en/latest/generated/biosanas.core.Record.html)

`biosanas.core.Record` describes one real attempt. The archive creates these
records. Read field values with attribute syntax. JSON reports use the same keys.

| Fields | Interpretation |
| --- | --- |
| `identifier`, `solution`, `architecture` | Canonical ID, representative numeric encoding and decoded design |
| `iteration`, `seed` | Zero-based round and actual evaluation seed |
| `status`, `error` | `success` or `failed` and an optional exception description |
| `score`, `fitness`, `metrics` | Raw objective, signed minimization loss and additional raw metrics. Failed records have no score or fitness. |
| `best_so_far` | Best original score up to and including this attempt, or `None` before the first success |
| `duration`, `training_seconds`, `inference_seconds` | Wall-clock seconds, with optional component timings |
| `parameters`, `epochs` | Optional trainable parameter count and epochs actually executed |

## Budget

[Signature and docstring](https://biosanas.readthedocs.io/en/latest/generated/biosanas.core.Budget.html)

`biosanas.core.Budget(evaluation_budget, optimizer_budget=None)` accounts for a
single run. The engine owns it. For a custom loop `reserve()` charges an attempt
before training and raises `RuntimeError` at exhaustion. `remaining` and
`optimizer_exhausted` expose the two limits.

Read `get_results()["counts"]` for `attempts`, `successful`, `failed`,
`unique_architectures`, `optimizer_calls`, `surrogate_predictions`,
`acquisition_evaluations`, `surrogate_fits` and the two configured budgets.
Within a round, duplicates can cost callbacks without another prediction.
Neither predictions nor acquisition calculations consume real attempts.
