"""
Search a discrete grid
======================

Replace neural training with an integer grid and a known numerical optimum.
"""

import numpy as np
from mealpy.swarm_based.PSO import OriginalPSO

from biosanas import ArchitectureSearch, BaseSearchSpace, Evaluation
from biosanas.surrogates import GaussianProcessSurrogate


class Grid(BaseSearchSpace):
    """Two independent choices from 0 through 9, encoded by two unit coordinates."""

    dimensions = 2
    size = 100  # Enables exact exhaustion detection after 100 distinct attempts.

    def decode(self, solution):
        # x=1 belongs to the last bin. Otherwise it would decode to 10.
        return tuple(min(9, int(10 * x)) for x in solution)

    def encode(self, architecture):
        # One representative per bin prevents duplicate inputs to the surrogate.
        return (np.array(architecture) + 0.5) / 10

    def validate(self, architecture):
        if len(architecture) != 2 or any(
            type(k) is not int or k not in range(10) for k in architecture
        ):
            raise ValueError("Two integers in [0, 9] required")


class Distance:
    """A stand-in for an expensive evaluation. The optimum is at (3, 7)."""

    direction = "min"

    def evaluate(self, architecture, *, seed):
        # For stochastic experiments, use np.random.default_rng(seed) here.
        # Only score determines the winner. The extra metric is for analysis.
        x, y = architecture
        return Evaluation(
            score=(x - 3) ** 2 + (y - 7) ** 2, metrics={"L1": abs(x - 3) + abs(y - 7)}
        )


def main() -> None:
    space = Grid()
    assert space.decode(space.encode((3, 7))) == (3, 7)
    search = ArchitectureSearch(
        space,
        Distance(),
        optimizer=OriginalPSO(epoch=3, pop_size=10),
        surrogate=GaussianProcessSurrogate(),
        evaluation_budget=15,
        initial_design_size=5,
        evaluations_per_iteration=2,
    )
    # A self-contained evaluator needs no train/validation arrays.
    search.fit()
    print("Best point and squared distance", search.best_architecture_, search.best_score_)
    print("Evaluation counts", search.get_results()["counts"])
    # A lookup reads a measured value without calling the evaluator again.
    best = search.archive_.lookup(search.best_architecture_)
    assert best.score == min(r.score for r in search.history_)
    print("Additional metric at that point", best.metrics)


# %%
# Check the returned point
# ------------------------
#
# The best measured point may differ from the known optimum. Its recorded score must
# equal the minimum observed loss.
if __name__ == "__main__":
    main()
