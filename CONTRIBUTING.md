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

## Pull requests

Work from a topic branch and open a pull request against main. The
[CI workflow](.github/workflows/ci.yml) runs Ruff, builds a source distribution
and wheel, checks package metadata with Twine and installs the wheel on Linux
with Python 3.10, 3.12 and 3.14. Each job exercises the tests, README Python
blocks, API pages and every annotated script. Keep each page runnable from
top to bottom. Add new examples to both README indexes.

## Maintainer release procedure

1. Set the same stable version in pyproject.toml and CITATION.cff. Put the
   matching dated entry first in CHANGELOG.md and update the installation
   command in README.md. Merge the release PR after its checks pass.
2. Before the first publication, configure a [PyPI pending trusted publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
   for project `biosanas`, owner `thieu1995`, repository `BioSANAS`, workflow
   `release.yml` and environment `pypi`. Keep these settings aligned after a
   repository transfer. No long-lived upload token is required.
3. Tag the verified main commit with `v` followed by the exact package version
   and push that tag. The [release workflow](.github/workflows/release.yml)
   validates main ancestry and version metadata, reuses CI, attaches the
   tested wheel and sdist to GitHub Releases and publishes those same files
   to PyPI. Publishing permissions are confined to the two deployment jobs.
4. Check both registries and verify the release file hashes. If publishing
   fails because an OIDC binding is missing, fix the binding and rerun only
   the failed job while the build artifacts are retained. Never move a
   published tag or reuse a published version for changed code.
