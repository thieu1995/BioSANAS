"""Search a classifier and save the exact validation winner."""

from mealpy.swarm_based.PSO import OriginalPSO
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from biosanas import ArchitectureSearch
from biosanas.acquisitions import ExpectedImprovement
from biosanas.evaluators import TorchEvaluator
from biosanas.search_spaces import MLPSearchSpace
from biosanas.surrogates import GaussianProcessSurrogate


def main():
    X, y = load_breast_cancer(return_X_y=True)
    X, test, y, labels = train_test_split(X, y, test_size=0.2, random_state=7, stratify=y)
    train, val, targets, truth = train_test_split(X, y, test_size=0.25, random_state=9, stratify=y)
    nas = ArchitectureSearch(
        MLPSearchSpace((1, 3), (8, 64)),
        TorchEvaluator("classification", "Accuracy", reporting_metrics=["AUC", "CEL"], epochs=5),
        optimizer=OriginalPSO(epoch=3, pop_size=8),
        surrogate=GaussianProcessSurrogate(),
        acquisition=ExpectedImprovement(xi=0.01),
        evaluation_budget=8,
        initial_design_size=4,
        evaluations_per_iteration=2,
        seed=42,
    ).fit(train, targets, val, truth)
    print("Best validation accuracy", nas.best_score_, nas.best_architecture_)
    print("Test", nas.evaluate(test, labels))
    print("Class order", nas.best_model_.classes_, nas.predict_proba(test[:2]))
    nas.save("classifier.pt")
    nas.export_results("classification.json")


if __name__ == "__main__":
    main()
