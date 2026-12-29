"""
Search for a binary classifier
==============================

Search a binary classifier, inspect the real archive and reload its weights.
"""

import argparse
from pathlib import Path

import numpy as np
from mealpy.swarm_based.PSO import OriginalPSO
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from biosanas import ArchitectureSearch
from biosanas.acquisitions import ExpectedImprovement
from biosanas.evaluators import TorchEvaluator
from biosanas.prediction import TorchPredictor
from biosanas.search_spaces import MLPSearchSpace
from biosanas.strategies import AcquisitionSelection
from biosanas.surrogates import GaussianProcessSurrogate


def main(output_dir: Path) -> None:
    # 60% train, 20% validation and 20% test. Stratification preserves class ratios.
    X, y = load_breast_cancer(return_X_y=True)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=7)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=9
    )

    # Each active layer can choose its own width, activation, dropout and BatchNorm.
    space = MLPSearchSpace(
        n_hidden_layers=(1, 3),
        hidden_units=(8, 64),
        activations=("relu", "gelu"),
        dropout=(0, 0.3),
        batch_normalization=True,
    )
    # The evaluator fits its scaler and label encoder on training rows only.
    # Accuracy determines the winner. AUC and cross-entropy are diagnostics.
    evaluator = TorchEvaluator(
        "classification",
        metric="Accuracy",
        reporting_metrics=["AUC", "CEL"],
        epochs=6,
        patience=2,
        batch_size=32,
        device="cpu",
        measure_inference=True,
    )

    # Train four random designs. GP predicts signed validation loss for PSO's proposals.
    # EI uses the GP's uncertainty and asks for a 0.01 improvement in accuracy.
    search = ArchitectureSearch(
        space,
        evaluator,
        optimizer=OriginalPSO(epoch=3, pop_size=8),
        surrogate=GaussianProcessSurrogate(random_state=42),
        acquisition=ExpectedImprovement(xi=0.01),
        selection_strategy=AcquisitionSelection(),
        evaluation_budget=8,
        initial_design_size=4,
        evaluations_per_iteration=2,
        seed=42,
    ).fit(X_train, y_train, X_val, y_val)

    # There is one history record per actual attempt, including failures.
    for attempt, record in enumerate(search.history_, 1):
        print(attempt, record.status, record.score, record.best_so_far, record.error)
    winner = search.archive_.best
    if winner is None:
        raise RuntimeError("Inspect failed attempts above before trying to predict")
    print("Selected architecture", winner.architecture)
    print("Validation accuracy", winner.score, "additional metrics", winner.metrics)
    print("Trainable parameters", winner.parameters, "counters", search.get_results()["counts"])

    # Save history separately from the predictor. No fit or retraining occurs on load.
    output_dir.mkdir(exist_ok=True, parents=True)
    search.export_results(output_dir / "search.json")
    search.export_results(output_dir / "history.csv")
    search.save(output_dir / "winner.pt")
    predictor = TorchPredictor.load(output_dir / "winner.pt")
    np.testing.assert_allclose(predictor.predict_proba(X_val), search.predict_proba(X_val))

    # Only now score the untouched test data. Each probability column has a class label.
    print("Test metrics", predictor.evaluate(X_test, y_test))
    print("First prediction", predictor.predict(X_test[:1])[0])
    print(
        "Class probabilities",
        dict(zip(predictor.classes_, predictor.predict_proba(X_test[:1])[0], strict=True)),
    )


# %%
# Inspect the output directory
# ----------------------------
#
# Run the search to write the predictor, JSON report and CSV history. In a notebook
# these files go under results/binary.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/binary"))
    # In a notebook the kernel owns the command line. Use the default output directory.
    main(parser.parse_args([] if "__file__" not in globals() else None).output_dir)
