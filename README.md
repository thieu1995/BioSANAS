# BioSANAS

**Bio-inspired Surrogate-Assisted Neural Architecture Search**

[![CI](https://github.com/thieu1995/BioSANAS/actions/workflows/ci.yml/badge.svg)](https://github.com/thieu1995/BioSANAS/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/biosanas.svg)](https://pypi.org/project/biosanas/)
[![Python](https://img.shields.io/pypi/pyversions/biosanas.svg)](https://pypi.org/project/biosanas/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/thieu1995/BioSANAS/blob/main/LICENSE)

[User guide](https://github.com/thieu1995/BioSANAS/blob/main/docs/README.md) ·
[API reference](https://github.com/thieu1995/BioSANAS/blob/main/docs/api/README.md) ·
[Examples](https://github.com/thieu1995/BioSANAS/tree/main/examples) ·
[Benchmarks](https://github.com/thieu1995/BioSANAS/blob/main/docs/experiments.md) ·
[Releases](https://github.com/thieu1995/BioSANAS/releases) ·
[Issues](https://github.com/thieu1995/BioSANAS/issues)

BioSANAS searches for neural architectures under a limit on training runs.
A surrogate learns from real validation scores and screens new designs before
you train them. Only a trained and evaluated architecture can win.

Version **0.1.0** provides a PyTorch MLP backend for numeric tabular features,
binary or multiclass classification and single-output regression. The search
engine also supports [custom spaces and evaluators](https://github.com/thieu1995/BioSANAS/blob/main/docs/extensions.md).

## Install

Use a virtual environment with Python 3.10 or later. For a particular GPU
runtime, install the appropriate [PyTorch build](https://pytorch.org/get-started/locally/)
first. Every example below runs on CPU with local data.

```sh
python -m pip install biosanas==0.1.0
```

To run the scripts or contribute from source, use the repository checkout.

```sh
git clone https://github.com/thieu1995/BioSANAS.git
cd BioSANAS
python -m pip install -e ".[dev]"
python examples/classification.py
```

## Find a classifier in eight training attempts

This example reserves a test split before the search. The first four training
runs initialize the Gaussian process. Two rounds can then train two proposals
each. PSO evaluates the inexpensive acquisition function inside each round.

```python
from mealpy.swarm_based.PSO import OriginalPSO
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from biosanas import ArchitectureSearch
from biosanas.acquisitions import ExpectedImprovement
from biosanas.evaluators import TorchEvaluator
from biosanas.search_spaces import MLPSearchSpace
from biosanas.strategies import AcquisitionSelection
from biosanas.surrogates import GaussianProcessSurrogate

X, y = load_breast_cancer(return_X_y=True)
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=7)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=9
)

# Choose the range of architectures. Each active layer gets its own settings.
space = MLPSearchSpace(
    n_hidden_layers=(1, 3),
    hidden_units=(8, 64),
    activations=("relu", "gelu"),
    dropout=(0.0, 0.3),
    batch_normalization=True,
)
# Validation accuracy selects the winner. AUC and cross-entropy are reported separately.
evaluator = TorchEvaluator(
    "classification",
    metric="Accuracy",
    reporting_metrics=["AUC", "CEL"],
    epochs=6,
    patience=2,
    device="cpu",
)
search = ArchitectureSearch(
    space,
    evaluator,
    optimizer=OriginalPSO(epoch=3, pop_size=8),
    surrogate=GaussianProcessSurrogate(random_state=42),
    acquisition=ExpectedImprovement(xi=0.01),
    selection_strategy=AcquisitionSelection(),
    initial_design_size=4,
    evaluations_per_iteration=2,
    evaluation_budget=8,
    seed=42,
)
search.fit(X_train, y_train, X_val, y_val)
print("Validation accuracy", search.best_score_)
print("Winning MLP", search.best_architecture_)
print("Costs", search.get_results()["counts"])
```

For this configuration, expect eight attempts, two surrogate fits and up to
64 PSO callbacks in the two rounds. Duplicate proposals can reduce the
prediction count. A failed training attempt still uses one unit of budget.
Read the [worked tutorial](https://github.com/thieu1995/BioSANAS/blob/main/docs/tutorial.md)
for how to diagnose failures and interpret the archive.

### Predict, evaluate and reload

Continue with the fitted `search` above. The saved predictor contains the
winning weights, feature scaler and label order. No retraining takes place.

```python
from biosanas.prediction import TorchPredictor

# Inspect validation history before opening the test split.
for record in search.history_:
    print(record.iteration, record.score, record.best_so_far, record.error)

search.export_results("search.json")  # Configuration, environment, counters and history
search.export_results("history.csv")  # One row per real training attempt
search.save("winner.pt")
model = TorchPredictor.load("winner.pt")

print("Test metrics", model.evaluate(X_test, y_test))
print("Labels", model.predict(X_test[:3]))
print("Column order", model.classes_)
print("Probabilities", model.predict_proba(X_test[:3]))
```

## Choose a search method

Omit the optimizer for random sampling. Supply an optimizer for conventional
NAS and add a surrogate for assisted NAS. This example reuses the training and
validation splits from the classifier above. Each search has its own archive.

```python
from biosanas.optimizers import MealpyAdapter

# Pass a configured class, a MEALPY instance, or a factory that creates one.
pso = MealpyAdapter(OriginalPSO, epoch=3, pop_size=8)
random_search = ArchitectureSearch(space, evaluator, evaluation_budget=8, seed=42)
conventional = ArchitectureSearch(space, evaluator, optimizer=pso, evaluation_budget=8, seed=42)

for run in (random_search, conventional):
    run.fit(X_train, y_train, X_val, y_val)

for run in (random_search, conventional, search):
    counts = run.get_results()["counts"]
    print(run.method, run.best_score_, counts["attempts"], counts["surrogate_predictions"])
```

| Method | How a proposal gets evaluated | Runnable comparison |
| --- | --- | --- |
| Random | Draw and train a new architecture | [Four matched runs](https://github.com/thieu1995/BioSANAS/blob/main/examples/compare.py) |
| Conventional | MEALPY minimizes the signed real score, reusing cached evaluations | [Instance, class and factory](https://github.com/thieu1995/BioSANAS/blob/main/examples/custom_optimizer.py) |
| Assisted | Each round fits to the successful archive, runs a fresh MEALPY solve and trains selected proposals | [Classification walkthrough](https://github.com/thieu1995/BioSANAS/blob/main/examples/classification.py) |

## Switch to regression and a random forest

This independent example minimizes RMSE. The lower confidence bound favors
promising or uncertain designs. The diversity strategy chooses distinct
feature vectors within each batch. Forest spread is a measure of tree
disagreement and has no guarantee of calibrated posterior uncertainty.

```python
from mealpy.swarm_based.GWO import OriginalGWO
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

from biosanas import ArchitectureSearch
from biosanas.acquisitions import LowerConfidenceBound
from biosanas.evaluators import TorchEvaluator
from biosanas.search_spaces import MLPSearchSpace
from biosanas.strategies import DiverseSelection
from biosanas.surrogates import RandomForestSurrogate

X, y = make_regression(n_samples=240, n_features=5, noise=1, random_state=43)
# Measure the target in hundreds of its original units.
train, val, targets, actual = train_test_split(X, y / 100, test_size=0.25, random_state=7)
regressor = ArchitectureSearch(
    MLPSearchSpace((1, 2), (8, 32)),
    TorchEvaluator(
        "regression",
        "RMSE",
        reporting_metrics=["MAE", "R2"],
        epochs=8,
        learning_rate=0.01,
        device="cpu",
    ),
    optimizer=OriginalGWO(epoch=3, pop_size=8),
    surrogate=RandomForestSurrogate(n_estimators=24, random_state=42),
    acquisition=LowerConfidenceBound(kappa=1.5),
    selection_strategy=DiverseSelection(),
    initial_design_size=3,
    evaluation_budget=7,
    evaluations_per_iteration=2,
).fit(train, targets, val, actual)
print("Validation RMSE", regressor.best_score_)
print("Predictions in original units", 100 * regressor.predict(val[:3]))
```

## Inspect the classes directly

You can build an MLP or fit a surrogate independently of the optimizer. The
unit-cube representation serves MEALPY. The feature vector uses activity masks
and one-hot activations for surrogate training.

```python
import numpy as np

from biosanas.acquisitions import ProbabilityImprovement
from biosanas.architectures import MLPBuilder, TaskConfig
from biosanas.search_spaces import MLP, Layer, MLPSearchSpace
from biosanas.surrogates import GaussianProcessSurrogate

domain = MLPSearchSpace(n_hidden_layers=(1, 3), hidden_units=(8, 64))
spec = MLP((Layer(32, "gelu", dropout=0.2, batch_norm=True), Layer(16, "relu")))
assert domain.decode(domain.encode(spec)) == spec
network = MLPBuilder().build(spec, TaskConfig(input_dim=5, n_classes=3))
print(network)  # The final linear layer returns three raw logits.

# Use three illustrative measured losses to inspect a single candidate.
observed = domain.sample(3, np.random.default_rng(42))
features = np.stack([domain.features(a) for a in observed])
losses = np.array([0.38, 0.29, 0.34])
gp = GaussianProcessSurrogate().fit(features, losses)
mu, sigma = gp.predict(domain.features(spec)[None, :], return_std=True)
cost = ProbabilityImprovement(xi=0.01)(mu[0], sigma[0], losses.min())
print("Predicted loss", mu[0], "uncertainty", sigma[0], "PI cost", cost)
```

### API by task

| Task | Classes and methods |
| --- | --- |
| Configure a run and inspect results | [ArchitectureSearch, EvaluationArchive, Record, Budget](https://github.com/thieu1995/BioSANAS/blob/main/docs/api/search.md) |
| Sample, encode or build a network | [MLPSearchSpace, MLP, Layer, MLPBuilder, TaskConfig](https://github.com/thieu1995/BioSANAS/blob/main/docs/api/architectures.md) |
| Train, score and predict | [TorchEvaluator, PermetricsAdapter, Evaluation, TorchPredictor](https://github.com/thieu1995/BioSANAS/blob/main/docs/api/evaluation.md) |
| Configure MEALPY or a surrogate | [MealpyAdapter, GaussianProcessSurrogate, RandomForestSurrogate](https://github.com/thieu1995/BioSANAS/blob/main/docs/api/optimization.md) |
| Rank and select proposals | [Predicted fitness, EI, PI, LCB, UCB and four selectors](https://github.com/thieu1995/BioSANAS/blob/main/docs/api/selection.md) |
| Define new components | [Seven extension contracts](https://github.com/thieu1995/BioSANAS/blob/main/docs/extensions.md) |

The optimizer backend is [MEALPY](https://github.com/thieu1995/mealpy).
[Permetrics](https://github.com/thieu1995/permetrics) computes the configured
metrics. [scikit-learn](https://scikit-learn.org/) supplies preprocessing,
Gaussian processes and random forests.

### Validation metrics

| Input | Maximize | Minimize |
| --- | --- | --- |
| Class labels | AS (accuracy), BAS, PS, RS, F1S, MCC, CKS | HML |
| Probabilities | AUC | CEL (cross-entropy), BSL |
| Real values | R2, EVS | MAE, MSE, RMSE, ME, SMAPE |

Names are case-insensitive. `Accuracy`, `ACC`, `F1`, `ROC-AUC` and `LogLoss`
are recognized aliases. `reporting_metrics` never change the ranking.
See [metric inputs and constraints](https://github.com/thieu1995/BioSANAS/blob/main/docs/api/evaluation.md#permetricsadapter).

## Runnable examples

Run these scripts from a checkout. Each script includes comments explaining
what the main classes do and how to interpret their output.

| Script | What you learn |
| --- | --- |
| [build_mlp.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/build_mlp.py) | Inspect encodings, inactive layers, logits and shapes |
| [classification.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/classification.py) | Save, reload and test a binary classifier |
| [multiclass.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/multiclass.py) | Train a fixed MLP and check probability metrics with string labels |
| [regression.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/regression.py) | Minimize RMSE with GWO, a forest and a diverse batch |
| [compare.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/compare.py) | Compare random, conventional, GP and RF runs under the same budget |
| [custom_optimizer.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/custom_optimizer.py) | Configure MEALPY in three ways and compare proposal order |
| [model_management.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/model_management.py) | Call both surrogates, five acquisitions and four selectors directly |
| [checkpoint.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/checkpoint.py) | Increase a budget at a completed batch and verify the original history |
| [custom_space.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/custom_space.py) | Implement a search space and evaluator without importing PyTorch |

## Reproducible experiments

```sh
python benchmarks/run.py --dataset breast_cancer --method all \
  --optimizer PSO --surrogate GP --acquisition EI --selection acquisition \
  --trials 2 --evaluation-budget 20 --seed 42 --device cpu --output-dir results
```

The [benchmark runner](https://github.com/thieu1995/BioSANAS/blob/main/benchmarks/run.py)
records split indices, independent trial seeds, package versions, timings and
best-so-far curves. Compare methods at the same real attempt counts. Reserve
`--evaluate-test` for the final protocol. The [SLURM guide](https://github.com/thieu1995/BioSANAS/blob/main/docs/experiments.md)
covers independent job arrays. Deterministic mode is enabled by default.
Results may differ across devices, builds and package versions.

## Scope and roadmap

BioSANAS 0.1.0 evaluates one objective and one architecture at a time.
Training settings stay fixed per evaluator. Only the MLP backend ships with
model serialization. Recovery is supported between completed rounds for
random and assisted searches. A conventional solve cannot resume its population.
Surrogate overhead and noisy predictions can reduce the benefit of screening.
See [the algorithm and its limits](https://github.com/thieu1995/BioSANAS/blob/main/docs/method.md).

Future work includes adaptive model management, additional surrogates,
multiple objectives, variable fidelity, parallel evaluation and additional
network families.

## Contributing, license and citation

Read the [contributor guide](https://github.com/thieu1995/BioSANAS/blob/main/CONTRIBUTING.md)
and [changelog](https://github.com/thieu1995/BioSANAS/blob/main/CHANGELOG.md).
BioSANAS is distributed under the [MIT license](https://github.com/thieu1995/BioSANAS/blob/main/LICENSE).
Cite the software version with [CITATION.cff](https://github.com/thieu1995/BioSANAS/blob/main/CITATION.cff)
and include your commit, optimizer, metric and trial settings in published experiments.
