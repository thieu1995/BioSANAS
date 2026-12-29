# Optimizers and surrogates

[API index](README.md) · [Optimizer example](https://biosanas.readthedocs.io/en/latest/auto_examples/custom_optimizer.html) · [Surrogate example](https://biosanas.readthedocs.io/en/latest/auto_examples/model_management.html)

## MealpyAdapter

[Signature and docstring](https://biosanas.readthedocs.io/en/latest/generated/biosanas.optimizers.MealpyAdapter.html)

`biosanas.optimizers.MealpyAdapter(optimizer, **kwargs)` wraps a configured
MEALPY instance or calls a class or factory with the supplied keyword
arguments. Passing constructor options together with an existing instance
raises `ValueError`. A factory must return a concrete MEALPY optimizer.

```python
from mealpy.swarm_based.GWO import OriginalGWO
from biosanas.optimizers import MealpyAdapter

instance = MealpyAdapter(OriginalGWO(epoch=2, pop_size=8))
configured_class = MealpyAdapter(OriginalGWO, epoch=2, pop_size=8)
factory = MealpyAdapter(lambda: OriginalGWO(epoch=2, pop_size=8))
print(configured_class.configuration())
```

Pass one of these to `ArchitectureSearch(optimizer=..., ...)`. The search
also wraps unadapted instances, bare classes with their defaults and
zero-argument factories. The adapter takes a copy of the configured
prototype and starts a fresh solve per call. Select an algorithm supporting
serial scalar minimization on a bounded real vector. Check its population,
dimension and algorithm-specific restrictions.

`minimize(objective, *, dimensions, seed)` sends coordinates to a callable
returning a finite scalar cost. It returns `None`. The engine collects
candidates inside the objective callback and can stop a solve there. A direct
adapter call has no search budget manager.

```python
observations = []


def cost(x):
    value = float(((x - 0.3) ** 2).sum())
    observations.append((value, x.copy()))
    return value


instance.minimize(cost, dimensions=2, seed=9)
print("Best measured cost and inputs", min(observations, key=lambda pair: pair[0]))
```

## GaussianProcessSurrogate

[Signature and docstring](https://biosanas.readthedocs.io/en/latest/generated/biosanas.surrogates.GaussianProcessSurrogate.html)

`GaussianProcessSurrogate`
uses scikit-learn GaussianProcessRegressor. The default is a Matérn kernel
with fixed length scale one and smoothness 2.5. `alpha` adds diagonal noise.
Supply a kernel with trainable bounds to allow kernel parameter optimization.
The predictive standard deviation has a Gaussian process interpretation
conditional on the chosen kernel, hyperparameters and noise model.

## RandomForestSurrogate

[Signature and docstring](https://biosanas.readthedocs.io/en/latest/generated/biosanas.surrogates.RandomForestSurrogate.html)

`RandomForestSurrogate`
uses scikit-learn RandomForestRegressor. Use at least two trees. The
population standard deviation of tree predictions is an exploration
heuristic. It can be zero even when the forest is inaccurate.

## Shared regressor API

Both models expose `supports_uncertainty=True` and accept extra scikit-learn
estimator keywords. `scale_features` standardizes each feature column on the
observed archive. `normalize_y` centers and scales the target for fitting.
Predictions are converted back to the supplied loss units. A constant target
uses unit scale.

| Method | Input and output |
| --- | --- |
| `fit(X, y)` | Numeric feature matrix `(n, d)` and loss vector `(n,)`. Refits preprocessing and returns the same surrogate. |
| `predict(X)` | Mean loss vector for `(m, d)` new rows |
| `predict(X, return_std=True)` | Two vectors of length `m`, mean and standard deviation |
| `predict_uncertainty(X)` | Standard deviation vector alone |
| `configuration()` | Preprocessing and underlying estimator settings |

```python
import numpy as np
from biosanas.surrogates import GaussianProcessSurrogate, RandomForestSurrogate

X = np.array([[0.1], [0.4], [0.8]])
# Accuracy is maximized, so use negative accuracy as the training loss.
loss = -np.array([0.70, 0.83, 0.76])
queries = np.array([[0.2], [0.6]])
for model in (GaussianProcessSurrogate(), RandomForestSurrogate(n_estimators=32, random_state=7)):
    model.fit(X, loss)
    mean, std = model.predict(queries, return_std=True)
    np.testing.assert_allclose(std, model.predict_uncertainty(queries))
    print(type(model).__name__, "estimated accuracy", -mean, "spread", std)
```

When using `ArchitectureSearch`, pass positive accuracy as the evaluation
score. The engine handles the sign exactly once. A deterministic model can
use [PredictedFitness](selection.md#predictedfitness) with a selector that
does not require uncertainty.
