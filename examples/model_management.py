"""
Rank a pool of candidates
=========================

Inspect GP/RF predictions, acquisition costs and all four selection rules.
"""

import numpy as np

from biosanas import Candidate
from biosanas.acquisitions import (
    ExpectedImprovement,
    LowerConfidenceBound,
    PredictedFitness,
    ProbabilityImprovement,
    UpperConfidenceBound,
)
from biosanas.strategies import AcquisitionSelection, BestPredicted, DiverseSelection, MostUncertain
from biosanas.surrogates import GaussianProcessSurrogate, RandomForestSurrogate


def main() -> None:
    # Stand in for five real measurements of a loss on a one-dimensional domain.
    X = np.array([[0.0], [0.15], [0.35], [0.75], [1.0]])
    y = np.array([0.7, 0.4, 0.28, 0.33, 0.6])
    proposals = np.array([[0.25], [0.4], [0.45], [0.6], [0.85]])
    best = float(y.min())
    for surrogate in (GaussianProcessSurrogate(alpha=1e-5), RandomForestSurrogate(n_estimators=32)):
        surrogate.fit(X, y)
        means, stds = surrogate.predict(proposals, return_std=True)
        print(type(surrogate).__name__)
        # The RF spread measures disagreement between trees. GP returns a posterior std.
        # EI and PI are negated internally so the optimizer always minimizes costs.
        acquisitions = [
            PredictedFitness(),
            ExpectedImprovement(xi=0.01),
            ProbabilityImprovement(),
            LowerConfidenceBound(kappa=1),
        ]
        pool = []
        for row, mean, std in zip(proposals, means, stds, strict=True):
            costs = [fn(float(mean), float(std), best) for fn in acquisitions]
            print("x", row[0], "std", round(std, 4), "mean, -EI, -PI, LCB", np.round(costs, 4))
            # This example chooses EI as the acquisition used by the selection stage.
            pool.append(Candidate(str(row[0]), row, float(mean), float(std), costs[1]))
        for strategy in (
            AcquisitionSelection(),
            BestPredicted(),
            MostUncertain(),
            DiverseSelection(),
        ):
            print(type(strategy).__name__, strategy.select(pool, count=2))
        assert len(y) == 5  # Predictions never become ground-truth observations.

    # For a maximization objective such as accuracy, negate the score before
    # calling an acquisition by hand. ArchitectureSearch does this automatically.
    print("Cost for accuracy 0.8 ± 0.05", UpperConfidenceBound(kappa=2)(-0.8, 0.05, -0.83))


# %%
# Compare rankings
# ----------------
#
# Inspect how often the proposal with the lowest predicted loss also wins under
# uncertainty-aware selection.
if __name__ == "__main__":
    main()
