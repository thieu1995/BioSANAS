"""
Connect a MEALPY optimizer
==========================

Use an instance, a configured class and a factory for conventional NAS.
"""

from mealpy.swarm_based.GWO import OriginalGWO
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from biosanas import ArchitectureSearch
from biosanas.evaluators import TorchEvaluator
from biosanas.optimizers import MealpyAdapter
from biosanas.search_spaces import MLPSearchSpace


def make_gwo():
    """A zero-argument factory can read experiment settings or build a custom variant."""
    return OriginalGWO(epoch=2, pop_size=6)


def main() -> None:
    X, y = load_iris(return_X_y=True)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=13, stratify=y
    )
    space = MLPSearchSpace((1, 2), (8, 32))
    # A bare class would use MEALPY's own defaults. MealpyAdapter lets us supply
    # explicit constructor arguments. The other forms are wrapped automatically.
    optimizers = {
        "instance": OriginalGWO(epoch=2, pop_size=6),
        "class": MealpyAdapter(OriginalGWO, epoch=2, pop_size=6),
        "factory": make_gwo,
    }
    traces = []
    for name, optimizer in optimizers.items():
        # Omitting a surrogate gives conventional NAS. Every new proposal is
        # trained, and the budget can stop GWO in the middle of an epoch.
        search = ArchitectureSearch(
            space,
            TorchEvaluator("classification", "AS", epochs=2, device="cpu"),
            optimizer=optimizer,
            evaluation_budget=8,
            seed=7,
        )
        search.fit(X_train, y_train, X_val, y_val)
        counts = search.get_results()["counts"]
        print(
            name,
            "calls",
            counts["optimizer_calls"],
            "trained",
            counts["attempts"],
            "best validation accuracy",
            search.best_score_,
        )
        traces.append([r.identifier for r in search.history_])
    # Same hyperparameters and seeds should propose the same architectures.
    assert traces[0] == traces[1] == traces[2]


# %%
# Compare proposal order
# ----------------------
#
# With identical parameters and seeds the three forms should produce the same
# evaluation history.
if __name__ == "__main__":
    main()
