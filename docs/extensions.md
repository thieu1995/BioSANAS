# Extending BioSANAS

The public contracts live in [interfaces.py](https://github.com/thieu1995/BioSANAS/blob/main/biosanas/interfaces.py) and
are re-exported by `biosanas`. Only `BaseSearchSpace` needs subclassing to
inherit default implementations. The other contracts are structural Python
protocols. See [the grid example](https://biosanas.readthedocs.io/en/latest/auto_examples/custom_space.html) for a complete
search without a neural network backend.

## Define a domain and a real evaluation

```python
import numpy as np
from biosanas import ArchitectureSearch, BaseSearchSpace, Evaluation


class Width(BaseSearchSpace):
    dimensions = 1
    size = 16

    def decode(self, solution):
        return min(16, int(16 * solution[0]) + 1)

    def encode(self, architecture):
        return np.array([(architecture - 0.5) / 16])

    def validate(self, architecture):
        if architecture not in range(1, 17):
            raise ValueError("Width outside domain")


class Cost:
    direction = "min"

    def evaluate(self, architecture, *, seed):
        return Evaluation(score=(architecture - 5) ** 2)


search = ArchitectureSearch(Width(), Cost(), evaluation_budget=16).fit()
assert search.best_architecture_ == 5
```

- `BaseSearchSpace` exposes a positive `dimensions` and optionally the number
  of distinct architectures in `size`. Return a finite vector in the closed
  unit cube from `encode`. Raise `ValueError` on invalid decodings or
  constraints. Override `sample(n_samples, rng)` for a different design.
- Override `canonicalize(spec)` to remove inactive choices before validation.
  Use immutable, JSON-compatible values or dataclasses with serializable fields.
  An architecture ID must cover everything that changes the evaluated design.
  Do not mutate a specification once returned. `features(spec)` defaults to
  the encoded vector. Override it to implement masks, one-hot encoding or
  another fixed-length finite representation suitable for the surrogate.
- `BaseEvaluator` declares `direction` as `"min"` or `"max"`. Return one
  `Evaluation` with a finite original score and optional `metrics`, `model`,
  `parameters`, `epochs`, `training_seconds` and `inference_seconds`.
  A failed attempt should raise an exception. An evaluator can implement
  `prepare(X_train, y_train, X_val, y_val)` to receive data from `fit`.
  The search never receives test data.
- A custom `Evaluation.model` can implement `predict`, `predict_proba`,
  `evaluate` and `save`. The fitted search delegates those operations to its
  incumbent. A purely numerical evaluator can omit the model.
- `BaseArchitectureBuilder.build(architecture, task_config)` constructs a new
  untrained model. For tabular PyTorch problems, pass a builder instance to
  `TorchEvaluator(builder=..., task=...)`. Its module must map a batch of
  float32 features to raw outputs of shape `(batch, task_config.output_dim)`.
  The evaluator infers `input_dim` and `n_classes`. Supply a corresponding
  serializer for custom networks. Other input modalities can provide a new
  evaluator and builder while keeping the engine unchanged.

## Optimizers

For a MEALPY optimizer, choose one form and pass it as `optimizer`.

```python
from mealpy.swarm_based.GWO import OriginalGWO
from biosanas.optimizers import MealpyAdapter

instance = OriginalGWO(epoch=10, pop_size=20)
with_options = MealpyAdapter(OriginalGWO, epoch=10, pop_size=20)
factory = lambda: OriginalGWO(epoch=10, pop_size=20)
```

A bare class uses its constructor defaults. The adapter constructs a prototype
once and deep-copies it per solve. Supply a fresh, copyable instance or a
factory returning one. The prototype's public `get_parameters()` supplies
configuration metadata. Each copy receives a dictionary problem with
`FloatVar` bounds, `minmax="min"`, and the guarded objective via
`solve(problem, mode="single", seed=...)`.

Compatible algorithms must support scalar, bounded real vectors, serial
callbacks and early exit via a callback exception. Population size, dimensional
restrictions and problem-specific constructor parameters remain the caller's
responsibility. BioSANAS tests PSO and GWO. Registry membership does not imply
that every algorithm or option combination works. In MEALPY 3.1 the non-console
mode can display a progress bar. For batch jobs set `TQDM_DISABLE=1` before
starting Python.

A custom `BaseOptimizer.minimize(objective, *, dimensions, seed)` may instead
call `objective(x)` for each proposal, using a local generator. It must not
suppress callback exceptions. The engine observes every proposal directly
and ignores any return value from `minimize`. No optimizer population state
is required.

## Surrogate, acquisition and batch policy

`BaseSurrogate.fit(X, y)` receives a matrix of canonical features and a
one-dimensional array of signed losses. `predict(X)` returns one loss per
row. Declare `supports_uncertainty=False` for a deterministic model. For
probabilistic models declare it true and implement `predict(X, return_std=True)`
returning means and nonnegative standard deviations in the same units.
The bundled surrogates also provide `predict_uncertainty(X)`.

A custom acquisition uses signed loss even when the original metric is
maximized. For example, the following utility seeks the largest positive
predicted improvement, treating all non-improvements as a tie.

```python
class GreedyImprovement:
    requires_uncertainty = False

    def __call__(self, mean, std, best):
        return -max(0.0, best - mean)
```

`BaseAcquisition` must return a finite cost to minimize. Set an optional
`direction` attribute to restrict the original objective. Both acquisitions
and `BaseSelectionStrategy` declare `requires_uncertainty`. Set it to true
when using predictive spread. The selector receives
`select(candidates, count)`, where each `Candidate` has `identifier`,
`features`, `mean`, `std` and `acquisition`. Return at most `count` unique
identifiers from that pool. Returning an empty list produces no progress.

For reproducible exports, any component may implement `configuration()` and
return its JSON-compatible options. Omit training data and fitted state.
Custom classes without this method are identified by qualified class name.
