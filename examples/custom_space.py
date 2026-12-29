"""A two-integer design problem without MLP or PyTorch dependencies."""

import numpy as np
from mealpy.swarm_based.PSO import OriginalPSO

from biosanas import ArchitectureSearch, BaseSearchSpace, Evaluation
from biosanas.surrogates import GaussianProcessSurrogate


class Grid(BaseSearchSpace):
    dimensions = 2
    size = 100

    def decode(self, solution):
        return tuple(min(9, int(10 * x)) for x in solution)

    def encode(self, architecture):
        return (np.array(architecture) + 0.5) / 10

    def validate(self, architecture):
        if len(architecture) != 2 or any(k not in range(10) for k in architecture):
            raise ValueError("Two integers in [0, 9] required")


class Distance:
    direction = "min"

    def evaluate(self, architecture, *, seed):
        x, y = architecture
        return Evaluation((x - 3) ** 2 + (y - 7) ** 2)


if __name__ == "__main__":
    search = ArchitectureSearch(
        Grid(),
        Distance(),
        optimizer=OriginalPSO(epoch=3, pop_size=10),
        surrogate=GaussianProcessSurrogate(),
        evaluation_budget=15,
        initial_design_size=5,
        evaluations_per_iteration=2,
    ).fit()
    print(search.best_architecture_, search.best_score_, search.get_results()["counts"])
