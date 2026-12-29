"""
Combine exploitation and exploration
=====================================

Reserve one position per batch for a design with high predictive uncertainty.
"""

from collections.abc import Sequence

from mealpy.swarm_based.PSO import OriginalPSO
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

from biosanas import ArchitectureSearch, Candidate
from biosanas.acquisitions import UpperConfidenceBound
from biosanas.evaluators import TorchEvaluator
from biosanas.search_spaces import MLPSearchSpace
from biosanas.strategies import AcquisitionSelection, MostUncertain
from biosanas.surrogates import GaussianProcessSurrogate


class ExploreLast:
    """Use the final slot for exploration only when at least two slots remain."""

    requires_uncertainty = True

    def select(self, candidates: Sequence[Candidate], count: int) -> list[str]:
        # A partially filled final batch may have only one free slot.
        if count < 2:
            return AcquisitionSelection().select(candidates, count)

        # Candidate IDs are how the search engine looks up a proposal.
        # Exclude the first group before selecting the uncertain design.
        chosen = AcquisitionSelection().select(candidates, count - 1)
        remaining = [c for c in candidates if c.identifier not in chosen]
        return chosen + MostUncertain().select(remaining, 1)


def main() -> None:
    X, y = load_wine(return_X_y=True)
    train, val, y_train, y_val = train_test_split(X, y, stratify=y, random_state=5)
    # UCB is appropriate for a maximized score. The GP provides a standard
    # deviation for both the acquisition and the custom selection strategy.
    search = ArchitectureSearch(
        MLPSearchSpace((1, 2), (8, 32)),
        TorchEvaluator("classification", "Accuracy", epochs=4, device="cpu"),
        optimizer=OriginalPSO(epoch=2, pop_size=8),
        surrogate=GaussianProcessSurrogate(),
        acquisition=UpperConfidenceBound(kappa=0.5),
        selection_strategy=ExploreLast(),
        evaluation_budget=8,
        initial_design_size=3,
        evaluations_per_iteration=2,
        seed=5,
    ).fit(train, y_train, val, y_val)

    # After three initial observations the real batch sizes are 2, 2 and 1.
    assert len({record.identifier for record in search.history_}) == 8
    for record in search.history_:
        print("Round", record.iteration, "accuracy", record.score, "best", record.best_so_far)


# %%
# Check the final batch
# ---------------------
#
# Read the printed round numbers to see the smaller last batch. Every ID must be
# unique across all rounds.
if __name__ == "__main__":
    main()
