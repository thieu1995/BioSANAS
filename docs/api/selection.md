# Acquisition and candidate selection

[API index](README.md) · [Mathematics](../method.md#acquisition-formulas) · [Compare rankings](https://biosanas.readthedocs.io/en/latest/auto_examples/model_management.html)

An acquisition assigns a scalar cost to each proposal seen by the optimizer.
A batch policy chooses which cached proposals to train after the solve.
Use both components in the same search or call them independently.

## Acquisition calls

[Acquisition and selection reference](https://biosanas.readthedocs.io/en/latest/reference.html#acquisition-and-selection)

Import acquisitions from `biosanas.acquisitions`. Each object is callable
as `fn(mean, std, best)`. Provide the predicted mean loss, its standard
deviation and the best actual loss observed so far. **Smaller costs are
preferred.** For a metric to maximize, negate the mean score and incumbent
score while leaving the standard deviation nonnegative. The engine performs
that conversion for you.

### PredictedFitness

`PredictedFitness()` returns the mean signed loss. It accepts `std=None` and
is the only built-in choice for deterministic surrogates.

### ExpectedImprovement

`ExpectedImprovement(xi=0.0)` returns negative expected improvement under a
normal approximation. A positive margin `xi` requires a larger improvement.
At nearly zero standard deviation the cost is `-max(best - mean - xi, 0)`.

### ProbabilityImprovement

`ProbabilityImprovement(xi=0.0)` returns the negative probability of beating
the incumbent by more than the margin. At nearly zero standard deviation a
strict improvement costs −1, otherwise zero.

### LowerConfidenceBound

`LowerConfidenceBound(kappa=2.0)` is for minimizing objectives such as RMSE.
The cost is `mean - kappa * std`. Increasing `kappa` favors uncertain regions.

### UpperConfidenceBound

`UpperConfidenceBound(kappa=2.0)` is for maximizing objectives such as
accuracy. The cost in signed loss units equals the negative upper confidence
bound in original score units. Both confidence bounds require uncertainty
even when `kappa=0`. Negative or non-finite coefficients raise `ValueError`.

```python
from biosanas.acquisitions import (
    ExpectedImprovement,
    LowerConfidenceBound,
    PredictedFitness,
    ProbabilityImprovement,
    UpperConfidenceBound,
)

print(PredictedFitness()(0.25, None, 0.3))
print(ExpectedImprovement(xi=0.01)(0.25, 0.05, 0.3))
print(ProbabilityImprovement()(0.25, 0.05, 0.3))
print(LowerConfidenceBound(kappa=1)(0.25, 0.05, 0.3))
print(UpperConfidenceBound(kappa=2)(-0.8, 0.05, -0.83))  # -0.90
```

## Candidate

[Signature and docstring](https://biosanas.readthedocs.io/en/latest/generated/biosanas.Candidate.html)

`biosanas.Candidate(identifier, features, mean, std, acquisition)` holds
one transient proposal. The string ID refers to a canonical architecture.
`features` is a numeric vector, `mean` is the predicted loss, `std` is a
nonnegative spread or `None`, and `acquisition` is the minimized cost.
A candidate has no actual score. Only a real [Record](search.md#record)
can update the incumbent.

## Selection rules

Import from `biosanas.strategies`. All four implement `select(candidates, count)`
and return a list of IDs. The engine supplies unseen valid proposals, clips
`count` to remaining budget and available candidates, and rejects unknown
or repeated IDs from custom policies.

### AcquisitionSelection

`AcquisitionSelection()` returns the lowest acquisition costs. It is the default.

### BestPredicted

`BestPredicted()` returns the lowest predicted losses even if the optimizer
explored using a different acquisition.

### MostUncertain

`MostUncertain()` ranks by decreasing standard deviation. Deterministic
surrogates are rejected before the initial design.

### DiverseSelection

`DiverseSelection()` starts with the best acquisition cost. It repeatedly
chooses the candidate with the greatest minimum Euclidean distance to the
current batch. Feature scaling matters. The policy uses the search space's
feature vectors before any internal surrogate preprocessing.

```python
import numpy as np
from biosanas import Candidate
from biosanas.strategies import AcquisitionSelection, BestPredicted, DiverseSelection, MostUncertain

pool = [
    Candidate("A", np.array([0.0]), 0.2, 0.08, -0.10),
    Candidate("B", np.array([0.1]), 0.1, 0.01, -0.05),
    Candidate("C", np.array([0.9]), 0.4, 0.15, -0.02),
]
assert AcquisitionSelection().select(pool, 2) == ["A", "B"]
assert BestPredicted().select(pool, 2) == ["B", "A"]
assert MostUncertain().select(pool, 2) == ["C", "A"]
assert DiverseSelection().select(pool, 2) == ["A", "C"]
```
