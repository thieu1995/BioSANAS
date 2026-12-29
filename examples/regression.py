"""
Minimize regression error
=========================

Minimize validation RMSE with a random forest and diverse batches.
"""

from mealpy.swarm_based.GWO import OriginalGWO
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

from biosanas import ArchitectureSearch
from biosanas.acquisitions import LowerConfidenceBound
from biosanas.evaluators import TorchEvaluator
from biosanas.search_spaces import MLPSearchSpace
from biosanas.strategies import DiverseSelection
from biosanas.surrogates import RandomForestSurrogate


def main() -> None:
    X, y = make_regression(n_samples=240, n_features=5, noise=1, random_state=43)
    # Express all targets and RMSE in hundreds of the original units. The factor
    # is fixed in advance so no information is learned from held-out targets.
    X_dev, X_test, y_dev, y_test = train_test_split(X, y / 100, test_size=0.2, random_state=7)
    X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.25, random_state=9)

    # MSE drives gradient updates, validation loss controls early stopping, and
    # the lowest validation RMSE wins the architecture comparison.
    evaluator = TorchEvaluator(
        "regression",
        metric="RMSE",
        reporting_metrics=["MAE", "R2"],
        loss="mse",
        epochs=8,
        learning_rate=0.01,
        optimizer="adamw",
        patience=3,
        device="cpu",
    )

    # Each tree makes its own prediction. LCB uses their spread as a heuristic
    # exploration bonus. DiverseSelection starts with the best LCB then picks
    # a second design far from it in feature space.
    forest = RandomForestSurrogate(n_estimators=24, min_samples_leaf=1, random_state=42)
    search = ArchitectureSearch(
        MLPSearchSpace((1, 2), (8, 32)),
        evaluator,
        optimizer=OriginalGWO(epoch=3, pop_size=8),
        surrogate=forest,
        acquisition=LowerConfidenceBound(kappa=1.5),
        selection_strategy=DiverseSelection(),
        initial_design_size=3,
        evaluation_budget=7,
        evaluations_per_iteration=2,
        seed=42,
    ).fit(X_train, y_train, X_val, y_val)

    print("Best validation RMSE", search.best_score_)
    print("Validation RMSE after each attempt", [r.best_so_far for r in search.history_])
    print("Held-out metrics", search.evaluate(X_test, y_test))
    # Regression returns a vector of numbers. Multiply by 100 to undo the unit change.
    print("First three predictions in original units", 100 * search.predict(X_test[:3]))


# %%
# Interpret the units
# -------------------
#
# The printed prediction vector restores the original scale. The reported validation
# RMSE uses the scaled targets.
if __name__ == "__main__":
    main()
