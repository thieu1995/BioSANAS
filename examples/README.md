# Annotated examples

[Gallery and notebook downloads](https://biosanas.readthedocs.io/en/latest/auto_examples/index.html) ·
[User guide](https://biosanas.readthedocs.io/en/latest/) · [API reference](https://biosanas.readthedocs.io/en/latest/reference.html)

Install the checkout with `python -m pip install -e .`. Each script runs
independently on CPU using local data. From the repository root, run
`python examples/classification.py --output-dir results/binary`. Open
`history.csv` for a row per attempt, `search.json` for the experiment report
and `winner.pt` with `TorchPredictor.load` for inference.

| Run from the checkout | Read online | What to inspect |
| --- | --- | --- |
| [`python examples/build_mlp.py`](build_mlp.py) | [From vector to network](https://biosanas.readthedocs.io/en/latest/auto_examples/build_mlp.html) | Inspect activation masks, layer widths, logits and output shapes |
| [`python examples/classification.py`](classification.py) | [Binary classification](https://biosanas.readthedocs.io/en/latest/auto_examples/classification.html) | Run PSO with a GP and EI, then save and reload the winner |
| [`python examples/multiclass.py`](multiclass.py) | [Multiclass probabilities](https://biosanas.readthedocs.io/en/latest/auto_examples/multiclass.html) | Match class names to columns and check Permetrics scores |
| [`python examples/regression.py`](regression.py) | [Regression with GWO](https://biosanas.readthedocs.io/en/latest/auto_examples/regression.html) | Combine a random forest, lower confidence bound and diverse batches |
| [`python examples/missing_values.py`](missing_values.py) | [Incomplete feature tables](https://biosanas.readthedocs.io/en/latest/auto_examples/missing_values.html) | Fit an imputer before a random search and reuse it on new rows |
| [`python examples/compare.py`](compare.py) | [Compare four workflows](https://biosanas.readthedocs.io/en/latest/auto_examples/compare.html) | Hold the data and budget fixed across random, PSO, GP and RF runs |
| [`python examples/custom_optimizer.py`](custom_optimizer.py) | [MEALPY inputs](https://biosanas.readthedocs.io/en/latest/auto_examples/custom_optimizer.html) | Pass an optimizer instance, a class or a factory |
| [`python examples/model_management.py`](model_management.py) | [Candidate ranking](https://biosanas.readthedocs.io/en/latest/auto_examples/model_management.html) | Call two surrogates, five acquisitions and four selectors directly |
| [`python examples/checkpoint.py`](checkpoint.py) | [Recover a run](https://biosanas.readthedocs.io/en/latest/auto_examples/checkpoint.html) | Resume at a completed batch and check the original history |
| [`python examples/analyze_results.py`](analyze_results.py) | [Analyze exported results](https://biosanas.readthedocs.io/en/latest/auto_examples/analyze_results.html) | Join CSV and JSON records to recover the validation curve and winning model size |
| [`python examples/audit_budget.py`](audit_budget.py) | [Failures and exhaustion](https://biosanas.readthedocs.io/en/latest/auto_examples/audit_budget.html) | Inspect a failed evaluation, unique IDs and the surrogate training set |
| [`python examples/custom_space.py`](custom_space.py) | [Custom search domain](https://biosanas.readthedocs.io/en/latest/auto_examples/custom_space.html) | Implement a grid and evaluator without neural training |
| [`python examples/custom_builder.py`](custom_builder.py) | [Custom MLP builder](https://biosanas.readthedocs.io/en/latest/auto_examples/custom_builder.html) | Use a PyTorch builder with layer normalization and the standard evaluator |
| [`python examples/deterministic_surrogate.py`](deterministic_surrogate.py) | [Deterministic surrogate](https://biosanas.readthedocs.io/en/latest/auto_examples/deterministic_surrogate.html) | Wrap Ridge and select by predicted fitness without uncertainty |
| [`python examples/custom_selection.py`](custom_selection.py) | [Custom batch selection](https://biosanas.readthedocs.io/en/latest/auto_examples/custom_selection.html) | Reserve a batch slot for exploration and handle the last partial batch |

The audit example intentionally logs one failed evaluation. The checkpoint
and analysis examples use temporary directories. For repeated, independently
seeded trials see the [benchmark guide](https://biosanas.readthedocs.io/en/latest/experiments.html).
