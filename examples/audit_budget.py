"""
Audit failures and a finite budget
==================================

Simulate a failed attempt and verify which observations reach the surrogate.
"""

import numpy as np

from biosanas import ArchitectureSearch, Evaluation
from biosanas.search_spaces import MLP, MLPSearchSpace


class WidthExperiment:
    """Use an inexpensive synthetic loss to make failures easy to reproduce."""

    direction = "min"

    def evaluate(self, architecture: MLP, *, seed: int) -> Evaluation:
        width = architecture.layers[0].units
        if width == 9:
            # A real training loop could raise this after encountering NaN.
            # Never return a made-up score when an experiment fails.
            raise FloatingPointError("Intentional failure for width 9")
        return Evaluation(score=float((width - 10) ** 2))


def main() -> None:
    # Fix every choice except width. The space contains exactly three designs.
    space = MLPSearchSpace(
        n_hidden_layers=(1, 1),
        hidden_units=(8, 10),
        activations=("relu",),
        dropout=(0, 0),
        batch_normalization=False,
    )
    search = ArchitectureSearch(space, WidthExperiment(), evaluation_budget=8, seed=9).fit()
    report = search.get_results()
    counts = report["counts"]
    for row in search.history_:
        print(row.architecture.layers[0].units, row.status, row.score, row.error)

    # Sampling a duplicate costs nothing. The failed attempt costs one unit
    # and remains in the archive, so exhaustion stops the run early.
    assert report["termination"] == "space_exhausted"
    assert counts["attempts"] == counts["unique_architectures"] == space.size == 3
    assert counts["successful"] == 2 and counts["failed"] == 1

    # The archive builds a surrogate training matrix only from successes.
    features, losses = search.archive_.training_data(space)
    assert len(features) == 2
    np.testing.assert_array_equal(np.sort(losses), [0, 4])
    print("Observed losses", losses, "winning width", search.best_architecture_.layers[0].units)


# %%
# Check the expected failure
# --------------------------
#
# One intentional warning is expected. Only two rows reach the training matrix even
# though three attempts are charged.
if __name__ == "__main__":
    main()
