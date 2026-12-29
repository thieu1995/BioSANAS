# Changelog

## 0.1.0 — 2026-12-30

BioSANAS 0.1.0 introduces budgeted architecture search for supervised tabular
learning. It supports binary and multiclass classification and single-output
regression with PyTorch MLPs.

- Compare random sampling, conventional MEALPY search and archive-based
  surrogate assistance using the same real evaluation budget.
- Choose Gaussian process or random forest regression, five acquisition
  functions and four candidate selection strategies.
- Optimize one Permetrics validation metric and report additional scores.
- Export JSON and CSV histories, save the original winning predictor and
  resume random or assisted searches at completed rounds.
- Follow nine annotated examples and run paired benchmarks locally or as
  independent SLURM trials.

Install with `python -m pip install biosanas==0.1.0`.

[User guide](https://github.com/thieu1995/BioSANAS/blob/v0.1.0/docs/README.md) ·
[API reference](https://github.com/thieu1995/BioSANAS/blob/v0.1.0/docs/api/README.md) ·
[Examples](https://github.com/thieu1995/BioSANAS/tree/v0.1.0/examples)
