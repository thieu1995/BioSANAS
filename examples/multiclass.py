"""
Score multiclass probabilities
==============================

Train one three-class MLP directly and audit its metrics with Permetrics.
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from biosanas.evaluators import TorchEvaluator
from biosanas.metrics import PermetricsAdapter
from biosanas.search_spaces import MLP, Layer


def main() -> None:
    data = load_iris()
    # String labels make it easy to see the distinction between class names and indices.
    labels = data.target_names[data.target]
    X_train, X_val, y_train, y_val = train_test_split(
        data.data, labels, stratify=labels, random_state=3, test_size=0.25
    )
    architecture = MLP((Layer(24, "relu", batch_norm=True), Layer(12, "tanh", dropout=0.1)))
    evaluator = TorchEvaluator(
        "classification",
        "CEL",
        reporting_metrics=("AS", "F1"),
        epochs=5,
        learning_rate=0.01,
        device="cpu",
    )
    # prepare() infers the four features and three classes. evaluate() is a real
    # training run outside ArchitectureSearch, so count it in your own experiment.
    evaluator.prepare(X_train, y_train, X_val, y_val)
    observation = evaluator.evaluate(architecture, seed=11)
    model = observation.model
    probabilities = model.predict_proba(X_val)
    print("Columns", model.classes_, "matrix shape", probabilities.shape)
    print("Predicted species", model.predict(X_val[:5]))

    # PermetricsAdapter expects encoded labels. The column order must match the
    # encoding. CEL consumes probabilities, while AS and macro F1 use argmax.
    metrics = PermetricsAdapter("classification", "CEL", ("AS", "F1"))
    encoded = model.encoder.transform(y_val)
    scores = metrics.compute(encoded, probabilities)
    np.testing.assert_allclose(scores["CEL"], observation.score)
    assert scores["AS"] == observation.metrics["AS"]
    print("Validation metrics", scores, "direction for CEL", metrics.direction)


# %%
# Check the probability columns
# -----------------------------
#
# Follow the original string labels through the encoder. The probabilities in each
# row sum to one.
if __name__ == "__main__":
    main()
