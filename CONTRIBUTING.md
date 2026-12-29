# Contributing to BioSANAS

Use a clean Python 3.10 or newer environment. Install the development extra
and run the checks from the repository root.

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check .
ruff format --check .
python -m build
```

Keep the core independent of neural network families. New search spaces should
test both the representative encoding and surrogate features. New evaluators
should include an inexpensive integration test. For optimizer changes, test a
budget smaller than the population, duplicate proposals and failed evaluations.
Use explicit seeds and synthetic inputs whenever possible.

Describe any changed scientific assumptions, provide a runnable example and
update the relevant guide and changelog. Include the environment, command and
observed test result in a pull request. Never commit datasets, model weights,
checkpoints or private benchmark output.
