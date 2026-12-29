# BioSANAS 0.1.0 user guide

[Project home](../README.md) · [API reference](api/README.md) · [Annotated examples](../examples/README.md)

## Choose a starting point

| Your goal | Start here | Then try |
| --- | --- | --- |
| Get a model from a numeric table | [First search](tutorial.md) | [Classification](../examples/classification.py) |
| Predict numbers or multiple classes | [Training and scoring](api/evaluation.md) | [Regression](../examples/regression.py) or [multiclass](../examples/multiclass.py) |
| Understand the vector MEALPY sees | [Representations](api/architectures.md) | [Build and inspect a network](../examples/build_mlp.py) |
| Compare search methods | [Paired trials and SLURM](experiments.md) | [Run four methods](../examples/compare.py) |
| Select an acquisition or batch rule | [Formulas](method.md#acquisition-formulas) | [Inspect candidate rankings](../examples/model_management.py) |
| Recover or audit a run | [Archive and budgets](api/search.md) | [Resume a checkpoint](../examples/checkpoint.py) |
| Add your own search domain | [Extension contracts](extensions.md) | [Integer grid](../examples/custom_space.py) |

## What to measure

The expensive operation is usually training an architecture. Compare methods
using best **validation** score versus attempted real training runs. Include
failures and the initial design. A solver epoch, surrogate fit and training
attempt have different costs. Read [the accounting rules](method.md#limits-and-failure-policy)
before interpreting a report.

Use [the development guide](../CONTRIBUTING.md) to reproduce the checks and
[the changelog](../CHANGELOG.md) to identify the software version.
