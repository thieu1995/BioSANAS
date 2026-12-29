"""
Prepare a table with missing values
===================================

Fit a median imputer on training rows, then reuse it for validation and prediction.
"""

import numpy as np
from sklearn.datasets import load_wine
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

from biosanas import ArchitectureSearch
from biosanas.evaluators import TorchEvaluator
from biosanas.search_spaces import MLPSearchSpace


def main() -> None:
    # X is a numeric table with one row per sample. Replace these two lines
    # with your feature matrix and labels if your table already has gaps.
    X, y = load_wine(return_X_y=True)
    X[np.random.default_rng(5).random(X.shape) < 0.08] = np.nan

    # Reserve the final test rows before learning any preprocessing statistics.
    dev, test, y_dev, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=1)
    train, val, y_train, y_val = train_test_split(
        dev, y_dev, stratify=y_dev, test_size=0.25, random_state=2
    )
    # TorchEvaluator expects finite features. Learn one median per column from
    # training data only. It will fit its own feature scaler after imputation.
    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(train)
    X_val = imputer.transform(val)

    # Omitting an optimizer gives a random search baseline. Balanced accuracy
    # selects the winner. Macro F1 is an additional diagnostic.
    search = ArchitectureSearch(
        MLPSearchSpace(n_hidden_layers=(1, 2), hidden_units=(12, 36)),
        TorchEvaluator("classification", "BAS", reporting_metrics=["F1"], epochs=5, device="cpu"),
        evaluation_budget=4,
        seed=11,
    ).fit(X_train, y_train, X_val, y_val)
    print("Validation balanced accuracy", search.best_score_)

    # Keep the fitted imputer alongside the predictor. BioSANAS saves its own
    # scaler and label order, but cannot save steps applied before fit().
    X_test = imputer.transform(test)
    print("Held-out scores", search.evaluate(X_test, y_test))
    print("Predicted classes for three new rows", search.predict(X_test[:3]))


# %%
# Evaluate the selected model
# ---------------------------
#
# Apply the training medians before prediction. The held-out labels appear only in
# the final scoring call.
if __name__ == "__main__":
    main()
