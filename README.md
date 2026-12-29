# BioSANAS

**Bio-inspired Surrogate-Assisted Neural Architecture Search**

[![GitHub release](https://img.shields.io/github/v/release/thieu1995/BioSANAS?logo=github)](https://github.com/thieu1995/BioSANAS/releases/latest)
[![Release date](https://img.shields.io/github/release-date/thieu1995/BioSANAS)](https://github.com/thieu1995/BioSANAS/releases)
[![PyPI](https://img.shields.io/pypi/v/biosanas?logo=pypi&logoColor=white)](https://pypi.org/project/biosanas/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://pypi.org/project/biosanas/)
[![PyPI format](https://img.shields.io/pypi/format/biosanas)](https://pypi.org/project/biosanas/#files)
[![GitHub release downloads](https://img.shields.io/github/downloads/thieu1995/BioSANAS/total?logo=github&label=release%20downloads)](https://github.com/thieu1995/BioSANAS/releases/latest)
[![MIT license](https://img.shields.io/github/license/thieu1995/BioSANAS)](https://github.com/thieu1995/BioSANAS/blob/main/LICENSE)

[![CI](https://github.com/thieu1995/BioSANAS/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/thieu1995/BioSANAS/actions/workflows/ci.yml)
[![Release workflow](https://github.com/thieu1995/BioSANAS/actions/workflows/release.yml/badge.svg)](https://github.com/thieu1995/BioSANAS/actions/workflows/release.yml)
[![Read the Docs](https://readthedocs.org/projects/biosanas/badge/?version=latest)](https://biosanas.readthedocs.io/en/latest/)
[![PyTorch MLP](https://img.shields.io/badge/PyTorch-MLP-EE4C2C?logo=pytorch&logoColor=white)](https://biosanas.readthedocs.io/en/latest/generated/biosanas.architectures.MLPBuilder.html)
[![Jupyter examples](https://img.shields.io/badge/examples-15-00666c?logo=jupyter&logoColor=white)](https://biosanas.readthedocs.io/en/latest/auto_examples/index.html)
[![Open issues](https://img.shields.io/github/issues/thieu1995/BioSANAS)](https://github.com/thieu1995/BioSANAS/issues)
[![Stars](https://img.shields.io/github/stars/thieu1995/BioSANAS?logo=github)](https://github.com/thieu1995/BioSANAS/stargazers)
[![Cite this software](https://img.shields.io/badge/cite-CITATION.cff-6750a4?logo=googlescholar&logoColor=white)](https://github.com/thieu1995/BioSANAS/blob/main/CITATION.cff)

[📘 Documentation](https://biosanas.readthedocs.io/en/latest/) ·
[🚀 First search](https://biosanas.readthedocs.io/en/latest/tutorial.html) ·
[🧩 API reference](https://biosanas.readthedocs.io/en/latest/reference.html) ·
[📓 Examples](https://biosanas.readthedocs.io/en/latest/auto_examples/index.html) ·
[📊 Benchmarks](https://biosanas.readthedocs.io/en/latest/experiments.html) ·
[📝 Changelog](https://biosanas.readthedocs.io/en/latest/changelog.html) ·
[🤝 Contribute](https://github.com/thieu1995/BioSANAS/blob/main/CONTRIBUTING.md)

BioSANAS searches for neural architectures under a limit on training runs.
A surrogate learns from real validation scores and screens new designs before
you train them. Only a trained and evaluated architecture can win.

Version **0.1.0** provides a PyTorch MLP backend for numeric tabular features,
binary or multiclass classification and single-output regression. The search
engine also supports [custom spaces and evaluators](https://biosanas.readthedocs.io/en/latest/extensions.html).

## 📦 Install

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

## 🚀 Find a classifier in eight training attempts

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
Read the [worked tutorial](https://biosanas.readthedocs.io/en/latest/tutorial.html)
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

## 🧭 Choose a search method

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
| Random | Draw and train a new architecture | [Four matched runs](https://biosanas.readthedocs.io/en/latest/auto_examples/compare.html) |
| Conventional | MEALPY minimizes the signed real score, reusing cached evaluations | [Instance, class and factory](https://biosanas.readthedocs.io/en/latest/auto_examples/custom_optimizer.html) |
| Assisted | Each round fits to the successful archive, runs a fresh MEALPY solve and trains selected proposals | [Classification walkthrough](https://biosanas.readthedocs.io/en/latest/auto_examples/classification.html) |

## 📉 Switch to regression and a random forest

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

## 🔬 Inspect the classes directly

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

The [Python reference](https://biosanas.readthedocs.io/en/latest/reference.html) is generated from
docstrings. Open [ArchitectureSearch.fit](https://biosanas.readthedocs.io/en/latest/generated/biosanas.ArchitectureSearch.html#biosanas.ArchitectureSearch.fit)
for the training inputs, [TorchEvaluator](https://biosanas.readthedocs.io/en/latest/generated/biosanas.evaluators.TorchEvaluator.html)
for defaults and [MLPSearchSpace](https://biosanas.readthedocs.io/en/latest/generated/biosanas.search_spaces.MLPSearchSpace.html)
for encoding rules. The [API recipes](https://biosanas.readthedocs.io/en/latest/api/README.html)
below show how the components work together.

| Task | Classes and methods |
| --- | --- |
| Configure a run and inspect results | [ArchitectureSearch, EvaluationArchive, Record, Budget](https://biosanas.readthedocs.io/en/latest/api/search.html) |
| Sample, encode or build a network | [MLPSearchSpace, MLP, Layer, MLPBuilder, TaskConfig](https://biosanas.readthedocs.io/en/latest/api/architectures.html) |
| Train, score and predict | [TorchEvaluator, PermetricsAdapter, Evaluation, TorchPredictor](https://biosanas.readthedocs.io/en/latest/api/evaluation.html) |
| Configure MEALPY or a surrogate | [MealpyAdapter, GaussianProcessSurrogate, RandomForestSurrogate](https://biosanas.readthedocs.io/en/latest/api/optimization.html) |
| Rank and select proposals | [Predicted fitness, EI, PI, LCB, UCB and four selectors](https://biosanas.readthedocs.io/en/latest/api/selection.html) |
| Define new components | [Seven extension contracts](https://biosanas.readthedocs.io/en/latest/extensions.html) |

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
See [metric inputs and constraints](https://biosanas.readthedocs.io/en/latest/api/evaluation.html#permetricsadapter).

## 📓 Runnable examples

Open a lesson to read the walkthrough or download a Python file or Jupyter
notebook. The [gallery](https://biosanas.readthedocs.io/en/latest/auto_examples/index.html)
also offers both complete collections as ZIP files. Each example runs on CPU
with local data. From a checkout, run `python examples/compare.py` to start.

| Walkthrough | What you learn | Source |
| --- | --- | --- |
| [From vector to network](https://biosanas.readthedocs.io/en/latest/auto_examples/build_mlp.html) | Inspect activation masks, layer widths, logits and output shapes | [build_mlp.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/build_mlp.py) |
| [Binary classification](https://biosanas.readthedocs.io/en/latest/auto_examples/classification.html) | Run PSO with a GP and EI, then save and reload the winner | [classification.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/classification.py) |
| [Multiclass probabilities](https://biosanas.readthedocs.io/en/latest/auto_examples/multiclass.html) | Match class names to columns and check Permetrics scores | [multiclass.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/multiclass.py) |
| [Regression with GWO](https://biosanas.readthedocs.io/en/latest/auto_examples/regression.html) | Combine a random forest, lower confidence bound and diverse batches | [regression.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/regression.py) |
| [Incomplete feature tables](https://biosanas.readthedocs.io/en/latest/auto_examples/missing_values.html) | Fit an imputer before a random search and reuse it on new rows | [missing_values.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/missing_values.py) |
| [Compare four workflows](https://biosanas.readthedocs.io/en/latest/auto_examples/compare.html) | Hold the data and budget fixed across random, PSO, GP and RF runs | [compare.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/compare.py) |
| [MEALPY inputs](https://biosanas.readthedocs.io/en/latest/auto_examples/custom_optimizer.html) | Pass an optimizer instance, a class or a factory | [custom_optimizer.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/custom_optimizer.py) |
| [Candidate ranking](https://biosanas.readthedocs.io/en/latest/auto_examples/model_management.html) | Call two surrogates, five acquisitions and four selectors directly | [model_management.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/model_management.py) |
| [Recover a run](https://biosanas.readthedocs.io/en/latest/auto_examples/checkpoint.html) | Resume at a completed batch and check the original history | [checkpoint.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/checkpoint.py) |
| [Analyze exported results](https://biosanas.readthedocs.io/en/latest/auto_examples/analyze_results.html) | Join CSV and JSON records to recover the validation curve and winning model size | [analyze_results.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/analyze_results.py) |
| [Failures and exhaustion](https://biosanas.readthedocs.io/en/latest/auto_examples/audit_budget.html) | Inspect a failed evaluation, unique IDs and the surrogate training set | [audit_budget.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/audit_budget.py) |
| [Custom search domain](https://biosanas.readthedocs.io/en/latest/auto_examples/custom_space.html) | Implement a grid and evaluator without neural training | [custom_space.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/custom_space.py) |
| [Custom MLP builder](https://biosanas.readthedocs.io/en/latest/auto_examples/custom_builder.html) | Use a PyTorch builder with layer normalization and the standard evaluator | [custom_builder.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/custom_builder.py) |
| [Deterministic surrogate](https://biosanas.readthedocs.io/en/latest/auto_examples/deterministic_surrogate.html) | Wrap Ridge and select by predicted fitness without uncertainty | [deterministic_surrogate.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/deterministic_surrogate.py) |
| [Custom batch selection](https://biosanas.readthedocs.io/en/latest/auto_examples/custom_selection.html) | Reserve a batch slot for exploration and handle the last partial batch | [custom_selection.py](https://github.com/thieu1995/BioSANAS/blob/main/examples/custom_selection.py) |

## 🧪 Reproducible experiments

```sh
python benchmarks/run.py --dataset breast_cancer --method all \
  --optimizer PSO --surrogate GP --acquisition EI --selection acquisition \
  --trials 2 --evaluation-budget 20 --seed 42 --device cpu --output-dir results
```

The [benchmark runner](https://github.com/thieu1995/BioSANAS/blob/main/benchmarks/run.py)
records split indices, independent trial seeds, package versions, timings and
best-so-far curves. Compare methods at the same real attempt counts. Reserve
`--evaluate-test` for the final protocol. The [SLURM guide](https://biosanas.readthedocs.io/en/latest/experiments.html)
covers independent job arrays. Deterministic mode is enabled by default.
Results may differ across devices, builds and package versions.

## 🗺️ Scope and roadmap

BioSANAS 0.1.0 evaluates one objective and one architecture at a time.
Training settings stay fixed per evaluator. Only the MLP backend ships with
model serialization. Recovery is supported between completed rounds for
random and assisted searches. A conventional solve cannot resume its population.
Surrogate overhead and noisy predictions can reduce the benefit of screening.
See [the algorithm and its limits](https://biosanas.readthedocs.io/en/latest/method.html).

Future work includes adaptive model management, additional surrogates,
multiple objectives, variable fidelity, parallel evaluation and additional
network families.

## 🤝 Contributing, license and citation

Read the [contributor guide](https://github.com/thieu1995/BioSANAS/blob/main/CONTRIBUTING.md)
and [changelog](https://github.com/thieu1995/BioSANAS/blob/main/CHANGELOG.md).
BioSANAS is distributed under the [MIT license](https://github.com/thieu1995/BioSANAS/blob/main/LICENSE).
Cite the software version with [CITATION.cff](https://github.com/thieu1995/BioSANAS/blob/main/CITATION.cff)
and include your commit, optimizer, metric and trial settings in published experiments.
