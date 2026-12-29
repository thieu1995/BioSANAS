# API recipes

[Generated API reference](https://biosanas.readthedocs.io/en/latest/reference.html) · [Guide](../README.md) · [Tutorial](../tutorial.md) · [Examples](https://biosanas.readthedocs.io/en/latest/auto_examples/index.html)

Use these imports in BioSANAS 0.1.0. These recipes cover inputs, outputs,
validation rules and executable Python examples. Follow the signature links
for defaults, methods and source code.
Run blocks on the same page in order.

| Module | Public objects |
| --- | --- |
| `biosanas` | [ArchitectureSearch](search.md#architecturesearch), [Evaluation](evaluation.md#evaluation), [Candidate](selection.md#candidate) |
| `biosanas.core` | [EvaluationArchive](search.md#evaluationarchive), [Record](search.md#record), [Budget](search.md#budget), [architecture_id](search.md#architecture_id) |
| `biosanas.search_spaces` | [Layer](architectures.md#layer), [MLP](architectures.md#mlp), [MLPSearchSpace](architectures.md#mlpsearchspace) |
| `biosanas.architectures` | [TaskConfig](architectures.md#taskconfig), [MLPBuilder](architectures.md#mlpbuilder) |
| `biosanas.evaluators` | [TorchEvaluator](evaluation.md#torchevaluator) |
| `biosanas.metrics` | [PermetricsAdapter](evaluation.md#permetricsadapter) |
| `biosanas.prediction` | [TorchPredictor](evaluation.md#torchpredictor) |
| `biosanas.optimizers` | [MealpyAdapter](optimization.md#mealpyadapter) |
| `biosanas.surrogates` | [GaussianProcessSurrogate](optimization.md#gaussianprocesssurrogate), [RandomForestSurrogate](optimization.md#randomforestsurrogate) |
| `biosanas.acquisitions` | [PredictedFitness](selection.md#predictedfitness), [ExpectedImprovement](selection.md#expectedimprovement), [ProbabilityImprovement](selection.md#probabilityimprovement), [LowerConfidenceBound](selection.md#lowerconfidencebound), [UpperConfidenceBound](selection.md#upperconfidencebound) |
| `biosanas.strategies` | [AcquisitionSelection](selection.md#acquisitionselection), [BestPredicted](selection.md#bestpredicted), [MostUncertain](selection.md#mostuncertain), [DiverseSelection](selection.md#diverseselection) |

## Extension contracts

All seven contracts are available from `biosanas`. Subclass `BaseSearchSpace`
to inherit sampling and feature defaults. Other components can satisfy the
protocols structurally. The [extension guide](../extensions.md) covers
exceptions, configuration export and a runnable custom search.

| Contract | Required behavior |
| --- | --- |
| `BaseSearchSpace` | Positive `dimensions`, `decode(solution)`, `encode(architecture)` and `validate(architecture)`. Override `canonicalize`, `features` and `sample` when needed. |
| `BaseArchitectureBuilder` | `build(architecture, task_config)` returns a fresh model. |
| `BaseEvaluator` | `direction` is `"min"` or `"max"`. `evaluate(architecture, *, seed)` returns `Evaluation` or raises. |
| `BaseOptimizer` | `minimize(objective, *, dimensions, seed)` reports all proposals via the serial callback. |
| `BaseSurrogate` | `supports_uncertainty`, `fit(X, y)`, `predict(X)` and optional `predict(X, return_std=True)`. |
| `BaseAcquisition` | `requires_uncertainty` and `__call__(mean, std, best)` return a finite cost to minimize. |
| `BaseSelectionStrategy` | `requires_uncertainty` and `select(candidates, count)` return unique pool IDs within the requested limit. |
