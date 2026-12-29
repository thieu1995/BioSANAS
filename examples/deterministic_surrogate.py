"""
Use a deterministic surrogate
=============================

Adapt scikit-learn Ridge to rank designs using predicted loss alone.
"""

from mealpy.swarm_based.PSO import OriginalPSO
from sklearn.datasets import load_iris
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

from biosanas import ArchitectureSearch
from biosanas.acquisitions import PredictedFitness
from biosanas.evaluators import TorchEvaluator
from biosanas.search_spaces import MLPSearchSpace
from biosanas.strategies import BestPredicted


class RidgeSurrogate:
    """Expose the deterministic part of the BaseSurrogate protocol."""

    supports_uncertainty = False

    def __init__(self, alpha: float):
        self.regressor = Ridge(alpha=alpha)

    def fit(self, X, y):
        # X contains one row per successful architecture. BioSANAS has
        # already signed y for minimization, including maximization metrics.
        self.regressor.fit(X, y)
        return self

    def predict(self, X, *, return_std=False):
        if return_std:
            raise ValueError("Ridge has no predictive standard deviation")
        return self.regressor.predict(X)

    def configuration(self):
        # This optional hook makes the chosen penalty visible in the JSON report.
        return {"alpha": self.regressor.alpha}


def main() -> None:
    X, y = load_iris(return_X_y=True)
    train, val, y_train, y_val = train_test_split(X, y, stratify=y, random_state=6)
    # Both components below can work without uncertainty. The default
    # ExpectedImprovement requires a standard deviation and would be rejected.
    search = ArchitectureSearch(
        MLPSearchSpace((1, 2), (8, 24)),
        TorchEvaluator("classification", metric="Accuracy", epochs=4, device="cpu"),
        optimizer=OriginalPSO(epoch=2, pop_size=8),
        surrogate=RidgeSurrogate(alpha=1.0),
        acquisition=PredictedFitness(),
        selection_strategy=BestPredicted(),
        initial_design_size=4,
        evaluations_per_iteration=2,
        evaluation_budget=8,
        seed=16,
    ).fit(train, y_train, val, y_val)

    # Inspect the *observed* accuracy. Predicted losses only ranked proposals.
    result = search.get_results()
    print("Validation accuracy", search.best_score_)
    print("Surrogate settings", result["configuration"]["surrogate"])
    print("Number of inexpensive predictions", result["counts"]["surrogate_predictions"])
    assert result["counts"]["surrogate_fits"] == 2


# %%
# Inspect the counters
# --------------------
#
# Two fits update the surrogate after the initial design. The expensive budget
# counts the initial four attempts and both two-design batches.
if __name__ == "__main__":
    main()
