# Annotated examples

[User guide](../docs/README.md) · [API reference](../docs/api/README.md)

Install the checkout with `python -m pip install -e .`. Run the following
commands from the repository root. Each script has a `main` entry point and
requires no data downloads. All neural examples run on CPU.

| Command | Read the code | Inspect the output |
| --- | --- | --- |
| `python examples/build_mlp.py` | [Layer, MLP, MLPSearchSpace, TaskConfig, MLPBuilder](build_mlp.py) | Coordinate vector, activity masks and output shapes |
| `python examples/multiclass.py` | [TorchEvaluator, PermetricsAdapter](multiclass.py) | Three probability columns in label order, CEL and macro F1 |
| `python examples/classification.py` | [ArchitectureSearch and TorchPredictor](classification.py) | Attempt history and held-out metrics, plus `winner.pt`, `search.json` and `history.csv` under `results/binary` |
| `python examples/regression.py` | [RandomForestSurrogate, LowerConfidenceBound, DiverseSelection](regression.py) | Running minimum RMSE and three predictions in original units |
| `python examples/compare.py` | [Random, PSO, GP, RF](compare.py) | Ten attempts per method, separate prediction counts and loss curves |
| `python examples/custom_optimizer.py` | [MealpyAdapter](custom_optimizer.py) | Matching proposal sequences for an instance, class and factory |
| `python examples/model_management.py` | [Candidate, five acquisitions and four selection rules](model_management.py) | How a ranking changes when you switch strategy without evaluating a network |
| `python examples/checkpoint.py` | [ArchitectureSearch.resume](checkpoint.py) | Two more attempts after five, with the original history preserved |
| `python examples/custom_space.py` | [BaseSearchSpace and Evaluation](custom_space.py) | Canonical integer point and measured squared distance |

Use `--output-dir` with the classifier to keep artifacts from different runs
separate. The checkpoint example writes only to a temporary directory. For
paired, independently seeded trials use the [benchmark CLI](../docs/experiments.md).
