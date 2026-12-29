"""
Compare four search workflows
=============================

Compare random, conventional and two assisted workflows at equal real budgets.
"""

from mealpy.swarm_based.PSO import OriginalPSO
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from biosanas import ArchitectureSearch
from biosanas.acquisitions import ExpectedImprovement
from biosanas.evaluators import TorchEvaluator
from biosanas.search_spaces import MLPSearchSpace
from biosanas.surrogates import GaussianProcessSurrogate, RandomForestSurrogate


def main() -> None:
    # Hold data, objective, training settings, representation and seed fixed.
    # This demonstration compares validation curves. No test set is consulted.
    X, y = load_iris(return_X_y=True)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=12, stratify=y
    )
    space = MLPSearchSpace((1, 2), (8, 32))
    pso = OriginalPSO(epoch=2, pop_size=8)
    budget = 10
    methods = [
        ("Random", None, None),
        ("PSO", pso, None),
        ("PSO + GP", pso, GaussianProcessSurrogate(random_state=42)),
        ("PSO + RF", pso, RandomForestSurrogate(n_estimators=24, random_state=42)),
    ]

    print("method       real   predicted   best CEL   parameters   seconds")
    for name, optimizer, surrogate in methods:
        # A fresh evaluator and archive isolate each experiment. For assisted
        # methods the first four observations count toward the ten total attempts.
        search = ArchitectureSearch(
            space,
            TorchEvaluator("classification", "CEL", epochs=4, device="cpu"),
            optimizer=optimizer,
            surrogate=surrogate,
            acquisition=ExpectedImprovement() if surrogate else None,
            initial_design_size=4,
            evaluation_budget=budget,
            evaluations_per_iteration=2,
            seed=42,
        ).fit(X_train, y_train, X_val, y_val)
        result = search.get_results()
        counts = result["counts"]
        assert counts["attempts"] == budget
        print(
            f"{name:10} {counts['attempts']:6} {counts['surrogate_predictions']:11} "
            f"{search.best_score_:10.4f} {result['best']['parameters']:12} {result['runtime_seconds']:9.3f}"
        )
        # The x-axis is attempted training runs. Lower cross-entropy is better.
        print("  best so far", [round(r.best_so_far, 4) for r in search.history_])
    # For conclusions about efficiency use repeated paired trials in benchmarks/run.py.


# %%
# Compare the same number of attempts
# -----------------------------------
#
# For each method, read the last element of the curve for final cross-entropy. Use
# multiple independent trials for research comparisons.
if __name__ == "__main__":
    main()
