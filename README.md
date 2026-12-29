# BioSANAS

**Bio-inspired Surrogate-Assisted Neural Architecture Search**

BioSANAS is a Python framework for single-objective neural architecture search.
Its goal is to spend fewer expensive network training runs on the way to a good
validation score. A surrogate can screen many designs cheaply. Only a real
evaluation can change the incumbent.

Version 0.1 provides a PyTorch MLP backend for numeric tabular data, binary and
multiclass classification, and single-output regression. The engine also accepts
independent search spaces, evaluators and optimizers. It makes no assumption
about network topology or a specific deep learning backend.

## Installation

Use Python 3.10 or newer. From a checkout, install the package in a virtual
environment.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

For use without development tools run `python -m pip install .`. Install a
PyTorch distribution appropriate for your system before BioSANAS if you need
a specific CUDA runtime. Use `device="cpu"`, `"cuda"` or `"auto"` (CUDA when
available, CPU otherwise). GPU visibility is controlled by the environment.

## Quick start

This small run optimizes validation accuracy and reports cross-entropy. The
test split stays outside the search. No example requires a dataset download.

```python
from mealpy.swarm_based.PSO import OriginalPSO
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from biosanas import ArchitectureSearch
from biosanas.acquisitions import ExpectedImprovement
from biosanas.evaluators import TorchEvaluator
from biosanas.search_spaces import MLPSearchSpace
from biosanas.surrogates import GaussianProcessSurrogate

X, y = load_breast_cancer(return_X_y=True)
X, X_test, y, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=7)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25, stratify=y, random_state=8)

nas = ArchitectureSearch(
    search_space=MLPSearchSpace(
        n_hidden_layers=(1, 3),
        hidden_units=(8, 64),
        activations=["relu", "gelu", "tanh"],
        dropout=(0.0, 0.4),
        batch_normalization=True,
    ),
    evaluator=TorchEvaluator(
        task="classification",
        metric="Accuracy",
        reporting_metrics=["CEL"],
        epochs=5,
        device="auto",
    ),
    optimizer=OriginalPSO(epoch=3, pop_size=8),
    surrogate=GaussianProcessSurrogate(),
    acquisition=ExpectedImprovement(xi=0.01),
    initial_design_size=4,
    evaluation_budget=10,
    evaluations_per_iteration=2,
    seed=42,
).fit(X_train, y_train, X_val, y_val)

print(nas.best_architecture_, nas.best_score_)
print(nas.get_results()["counts"])
print(nas.evaluate(X_test, y_test))
nas.export_results("search.json")
nas.export_results("history.csv")
nas.save("winner.pt")
```

The saved model contains the originally selected weights, label order and
training feature scaler. Restore it with
`from biosanas.prediction import TorchPredictor` and
`model = TorchPredictor.load("winner.pt")`. Call `model.predict(X)` for labels
or scalar predictions. Classifiers also provide `model.predict_proba(X)` with
columns ordered by `model.classes_`. The same prediction methods are available
on the fitted search. No automatic retraining takes place. Budget any separate
refit as a new experiment.

## Choosing a search method

`ArchitectureSearch` infers the workflow from the supplied components. Reuse
the same space, splits, training settings, objective and seed when comparing
methods. Count attempted real evaluations on the horizontal axis of a
convergence curve.

| Arguments beyond space and evaluator | Method | What the optimizer sees |
| --- | --- | --- |
| None | Random search | Independent draws from the space |
| `optimizer=...` | Conventional NAS | Signed real validation scores, cached by architecture |
| `optimizer=..., surrogate=...` | Surrogate-assisted NAS | A cheap acquisition cost after a random initial design |

For conventional NAS, each new valid proposal triggers training until a limit
is reached. For assisted NAS, each round fits a surrogate to the successful
archive, runs a fresh optimizer against that surrogate, and selects a batch
of previously unseen architectures for training. Each round starts a new
population. There is no population transfer between objective functions.
See the [algorithm and accounting guide](docs/method.md) for the exact rules.

### Components

| Component | Responsibility |
| --- | --- |
| `biosanas.core` | Budget, archive, candidate evaluation, search loops, results and checkpoints |
| `biosanas.search_spaces` | Variable depth and per-layer width, activation, dropout and batch normalization |
| `biosanas.architectures` | Build PyTorch modules from the architecture and dataset dimensions |
| `biosanas.evaluators` and `biosanas.metrics` | Train, validate and score via Permetrics |
| `biosanas.optimizers` | Adapt a compatible MEALPY instance, class or factory to serial bounded minimization |
| `biosanas.surrogates` | Gaussian process regression or random forest regression via scikit-learn |
| `biosanas.acquisitions` | Predicted fitness, expected improvement, probability of improvement and confidence bounds |
| `biosanas.strategies` | Rank by acquisition, mean loss, uncertainty or within-batch diversity |

The default acquisition is `ExpectedImprovement()`. Forest uncertainty is a
heuristic estimate from tree disagreement. When using a deterministic
surrogate, pass `PredictedFitness()` and a selection strategy that does not
require uncertainty. `LowerConfidenceBound` is for minimizing metrics and
`UpperConfidenceBound` for maximizing metrics.

MEALPY supplies the optimization algorithms. A configured instance such as
`OriginalPSO(epoch=5, pop_size=10)`, an optimizer class, or a zero-argument
factory is accepted. For explicit class arguments use
`MealpyAdapter(OriginalPSO, epoch=5, pop_size=10)`. See
[optimizer requirements and custom components](docs/extensions.md).

### Validation metrics

`TorchEvaluator` accepts one `metric` and a separate sequence of
`reporting_metrics`. Permetrics supplies all metric implementations and their
directions. Names are case-insensitive. Results use the canonical short codes.

| Inputs | Maximize | Minimize |
| --- | --- | --- |
| Predicted class labels | AS (accuracy), BAS, PS, RS, F1S, MCC, CKS | HML |
| Class probabilities | AUC | CEL (cross-entropy), BSL |
| Real-valued predictions | R2, EVS | MAE, MSE, RMSE, ME, SMAPE |

Aliases include `Accuracy`, `ACC`, `F1`, `ROC-AUC` and `LogLoss`. Precision,
recall and F1 use macro averaging. Probability metrics require every training
class to occur in the split being scored. Regression defaults to RMSE,
classification to accuracy. See [data, training and results](docs/method.md#training-and-inference).

## Examples and benchmarks

After installing, run any of these scripts from the checkout.

| Command | Demonstration |
| --- | --- |
| `python examples/classification.py` | Binary prediction, test metrics and saved classifier |
| `python examples/regression.py` | Regression with a forest, lower confidence bound and diverse batch |
| `python examples/custom_optimizer.py` | A MEALPY class with parameters and a factory |
| `python examples/compare.py` | Random and conventional NAS, plus a GP versus RF comparison on multiclass data |
| `python examples/custom_space.py` | Independent integer design problem and evaluator without PyTorch |

For an experiment with paired seeds and splits, select all three methods.

```sh
python benchmarks/run.py --dataset breast_cancer --method all \
  --optimizer PSO --surrogate GP --acquisition EI --selection acquisition \
  --trials 2 --evaluation-budget 20 --seed 42 --device cpu --output-dir results
```

Each trial writes split indices, seed information, environment versions,
configuration, timings and convergence histories to its own directory.
`--evaluate-test` scores winners after all requested searches. Keep the test
split untouched during method development. See [benchmarking on local machines
and SLURM](docs/experiments.md).

## Reproducibility and extension

Use explicit seeds and record package versions, device, data splits and
configuration. PyTorch deterministic execution is enabled by default. Equal
seeds do not guarantee bitwise equality across hardware or dependency versions.
The CPU development environment used Python 3.12, MEALPY 3.1.0, Permetrics
2.2.0, PyTorch 2.16.0 and scikit-learn 1.10.0.

New architectures need a search space and a compatible builder/evaluator.
The engine only handles canonical specifications and scalar observations.
The [extension guide](docs/extensions.md) covers all seven component contracts.
See [CONTRIBUTING.md](CONTRIBUTING.md) for tests and development setup.

## Scope and roadmap

- Version 0.1 supports one objective, serial evaluations, numeric tabular
  features and one target. Training settings are fixed per evaluator. Only
  the MLP backend ships with built-in model serialization.
- Searches cache failed and successful attempts. Repeated trials run as separate
  searches. Random and assisted searches can checkpoint at completed rounds.
  Conventional MEALPY population resumption is unsupported.
- A surrogate can add overhead or select poor candidates. Estimate the
  benefit empirically on your own tasks and budgets.
- Future work includes adaptive model management, additional surrogates,
  multiple objectives, variable fidelity, parallel evaluation and builders for
  other network families such as convolutional, recurrent and transformer models.

## License and citation

BioSANAS is distributed under the [MIT license](LICENSE). When reporting an
experiment, cite the software version with [CITATION.cff](CITATION.cff) and
record the commit, optimizer class, metric and full trial settings. Credit
MEALPY, Permetrics, PyTorch and scikit-learn as appropriate.
