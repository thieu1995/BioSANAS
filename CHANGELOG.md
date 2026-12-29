# Changelog

Changes are grouped by the workflow they affect. Released versions follow
[Semantic Versioning](https://semver.org/). The
[comparison with v0.1.0](https://github.com/thieu1995/BioSANAS/compare/v0.1.0...main)
tracks changes on `main`.

## 🛠️ Unreleased

### 📚 Documentation

- Publish the [user guide](https://biosanas.readthedocs.io/en/latest/),
  [API reference](https://biosanas.readthedocs.io/en/latest/reference.html)
  and [example gallery](https://biosanas.readthedocs.io/en/latest/auto_examples/index.html)
  on Read the Docs. Sphinx reads signatures and NumPy-style docstrings from the checkout.
- Document evaluation failures, metric direction, inference, recovery and
  component contracts in the Python API.
- Add six runnable examples covering imputation, custom builders, deterministic
  surrogates, batch selection, failure accounting and analysis of exported results.
  All gallery entries include Python and Jupyter downloads.

### 🔧 Developer tooling

- Build the documentation on pull requests and pushes to `main`. Fail CI on
  Sphinx warnings, broken documentation targets or missing example downloads.
- Extract release notes by version heading so nested sections and unreleased
  changes stay separate.

## 0.1.0 — 2026-12-30

[GitHub release](https://github.com/thieu1995/BioSANAS/releases/tag/v0.1.0) ·
[PyPI distribution](https://pypi.org/project/biosanas/0.1.0/) ·
[Source at v0.1.0](https://github.com/thieu1995/BioSANAS/tree/v0.1.0)

### 🚀 Search engine

- Introduced `ArchitectureSearch` with random, conventional MEALPY and
  surrogate-assisted search under a shared limit on real attempts.
- Added canonical architecture IDs, duplicate detection, finite-space
  termination and separate counters for failures, predictions and acquisitions.
- Exposed seven extension contracts for custom search components.

### 🧠 Architectures and evaluation

- Added variable-depth PyTorch MLPs for binary classification, multiclass
  classification and single-output regression on numeric tables.
- Integrated Permetrics objectives and independent reporting metrics.
  Preprocessing uses only the training split.
- Added early stopping, CPU and CUDA execution and persistence of the
  selected predictor with its preprocessing state.

### 📈 Surrogate assistance

- Added Gaussian process and random forest regressors, predicted fitness,
  expected and probability of improvement, and lower and upper confidence bounds.
- Added batch selection by acquisition cost, predicted loss, uncertainty or
  feature diversity. Only successful observations train the surrogate.

### 🧪 Experiments and distribution

- Added JSON and CSV histories, per-architecture seeds, environment reports and
  round-boundary recovery for random and assisted searches.
- Shipped [nine annotated examples](https://github.com/thieu1995/BioSANAS/tree/v0.1.0/examples)
  and a [paired benchmark runner](https://github.com/thieu1995/BioSANAS/blob/v0.1.0/benchmarks/run.py)
  for local and SLURM trials.
- Published the wheel and source distribution through GitHub Actions and
  PyPI Trusted Publishing.
