"""Optimize validation RMSE with a forest and a lower confidence bound."""

from mealpy.swarm_based.GWO import OriginalGWO
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

from biosanas import ArchitectureSearch
from biosanas.acquisitions import LowerConfidenceBound
from biosanas.evaluators import TorchEvaluator
from biosanas.search_spaces import MLPSearchSpace
from biosanas.strategies import DiverseSelection
from biosanas.surrogates import RandomForestSurrogate

X, y = make_regression(n_samples=240, n_features=5, noise=1, random_state=43)
X, test, y, truth = train_test_split(X, y / 100, test_size=0.2, random_state=7)
train, val, targets, labels = train_test_split(X, y, test_size=0.25, random_state=9)
nas = ArchitectureSearch(
    MLPSearchSpace((1, 2), (8, 32)),
    TorchEvaluator(
        "regression",
        "RMSE",
        reporting_metrics=["MAE", "R2"],
        epochs=8,
        learning_rate=0.01,
        patience=3,
    ),
    optimizer=OriginalGWO(epoch=3, pop_size=8),
    surrogate=RandomForestSurrogate(n_estimators=24, random_state=42),
    acquisition=LowerConfidenceBound(kappa=1.5),
    selection_strategy=DiverseSelection(),
    initial_design_size=3,
    evaluation_budget=7,
    evaluations_per_iteration=2,
).fit(train, targets, val, labels)
print("Best validation RMSE", nas.best_score_)
print("Test", nas.evaluate(test, truth))
print("Predictions", nas.predict(test[:3]))
