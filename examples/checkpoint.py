"""
Resume a search safely
======================

Resume an assisted search from a completed batch and audit the attempt count.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

from mealpy.swarm_based.PSO import OriginalPSO
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from biosanas import ArchitectureSearch
from biosanas.evaluators import TorchEvaluator
from biosanas.search_spaces import MLPSearchSpace
from biosanas.surrogates import GaussianProcessSurrogate


def main() -> None:
    X, y = load_iris(return_X_y=True)
    X_train, X_val, y_train, y_val = train_test_split(X, y, stratify=y, random_state=5)
    nas = ArchitectureSearch(
        MLPSearchSpace((1, 2), (8, 32)),
        TorchEvaluator("classification", "F1", epochs=2, device="cpu"),
        optimizer=OriginalPSO(epoch=2, pop_size=6),
        surrogate=GaussianProcessSurrogate(),
        initial_design_size=3,
        evaluations_per_iteration=2,
        evaluation_budget=5,
        seed=10,
    )
    # A checkpoint holds data, RNG state and the selected model. Use a private
    # persistent directory on a cluster. This demo removes its files on exit.
    with TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "round.pkl"
        nas.fit(X_train, y_train, X_val, y_val, checkpoint_path=checkpoint)
        # Load only a trusted pickle. Seven is the new total cap, not seven extra runs.
        continued = ArchitectureSearch.resume(checkpoint, evaluation_budget=7)
        assert continued.history_[:5] == nas.history_
        assert len(continued.history_) == 7
        print("Old validation F1", nas.best_score_, "new validation F1", continued.best_score_)
        print("Total counts", continued.get_results()["counts"])
        # An inference artifact contains weights and preprocessing, not the training data.
        continued.save(Path(directory) / "predictor.pt")


# %%
# Verify recovery
# ---------------
#
# The resumed run has seven total attempts. Compare its first five records to the
# original search.
if __name__ == "__main__":
    main()
