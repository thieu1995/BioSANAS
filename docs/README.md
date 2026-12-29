# User guide

[Project home](https://github.com/thieu1995/BioSANAS) · [API recipes](api/README.md) · [Annotated examples](https://biosanas.readthedocs.io/en/latest/auto_examples/index.html)

## Choose a starting point

| Your goal | Start here | Then try |
| --- | --- | --- |
| Get a model from a numeric table | [First search](tutorial.md) | [Classification](https://biosanas.readthedocs.io/en/latest/auto_examples/classification.html) |
| Predict numbers or multiple classes | [Training and scoring](api/evaluation.md) | [Regression](https://biosanas.readthedocs.io/en/latest/auto_examples/regression.html) or [multiclass](https://biosanas.readthedocs.io/en/latest/auto_examples/multiclass.html) |
| Understand the vector MEALPY sees | [Representations](api/architectures.md) | [Build and inspect a network](https://biosanas.readthedocs.io/en/latest/auto_examples/build_mlp.html) |
| Compare search methods | [Paired trials and SLURM](experiments.md) | [Run four methods](https://biosanas.readthedocs.io/en/latest/auto_examples/compare.html) |
| Select an acquisition or batch rule | [Formulas](method.md#acquisition-formulas) | [Inspect candidate rankings](https://biosanas.readthedocs.io/en/latest/auto_examples/model_management.html) |
| Recover or audit a run | [Archive and budgets](api/search.md) | [Resume a checkpoint](https://biosanas.readthedocs.io/en/latest/auto_examples/checkpoint.html) |
| Add your own search domain | [Extension contracts](extensions.md) | [Integer grid](https://biosanas.readthedocs.io/en/latest/auto_examples/custom_space.html) |

## Go further

- [Handle missing values](https://biosanas.readthedocs.io/en/latest/auto_examples/missing_values.html) without using validation data to fit an imputer.
- [Analyze a saved run](https://biosanas.readthedocs.io/en/latest/auto_examples/analyze_results.html) or [audit failed attempts](https://biosanas.readthedocs.io/en/latest/auto_examples/audit_budget.html).
- Customize the [PyTorch builder](https://biosanas.readthedocs.io/en/latest/auto_examples/custom_builder.html), [surrogate](https://biosanas.readthedocs.io/en/latest/auto_examples/deterministic_surrogate.html) or [batch selector](https://biosanas.readthedocs.io/en/latest/auto_examples/custom_selection.html).
- Check exact defaults and return types in the [generated reference](https://biosanas.readthedocs.io/en/latest/reference.html).

## What to measure

The expensive operation is usually training an architecture. Compare methods
using best **validation** score versus attempted real training runs. Include
failures and the initial design. A solver epoch, surrogate fit and training
attempt have different costs. Read [the accounting rules](method.md#limits-and-failure-policy)
before interpreting a report.

Use [the development guide](https://github.com/thieu1995/BioSANAS/blob/main/CONTRIBUTING.md) to reproduce the checks and
[the changelog](https://biosanas.readthedocs.io/en/latest/changelog.html) to identify the software version.
