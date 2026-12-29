"""
Inspect an exported experiment
==============================

Recover the convergence curve, cost counters and winning configuration from disk.
"""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from mealpy.swarm_based.PSO import OriginalPSO
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from biosanas import ArchitectureSearch
from biosanas.evaluators import TorchEvaluator
from biosanas.search_spaces import MLPSearchSpace
from biosanas.surrogates import RandomForestSurrogate


def summarize(directory: Path) -> None:
    # The JSON file contains run settings and environment metadata. Reading it
    # never loads model weights or runs another training epoch.
    report = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    print("Method", report["configuration"]["method"], "PyTorch", report["environment"]["torch"])
    counts = report["counts"]
    print("Real attempts", counts["attempts"], "predictions", counts["surrogate_predictions"])

    # CSV is convenient for spreadsheets. Count failed rows on the x-axis too.
    with (directory / "history.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == counts["attempts"]
    for attempt, row in enumerate(rows, 1):
        print(attempt, row["status"], "best validation loss", row["best_so_far"] or "unavailable")

    winner = report["best"]
    if winner is None:
        print("All evaluations failed", [row["error"] for row in rows])
        return
    # Nested CSV cells are JSON. Join by the stable ID, even when scores tie.
    winning_row = next(row for row in rows if row["identifier"] == winner["identifier"])
    assert json.loads(winning_row["architecture"]) == winner["architecture"]
    print("Selected layers", winner["architecture"]["layers"])
    print("Parameters", winner["parameters"], "extra metrics", winner["metrics"])


def main() -> None:
    X, y = load_iris(return_X_y=True)
    train, val, y_train, y_val = train_test_split(X, y, stratify=y, random_state=13)
    search = ArchitectureSearch(
        MLPSearchSpace((1, 2), (8, 32)),
        TorchEvaluator("classification", "CEL", reporting_metrics=["AS"], epochs=3, device="cpu"),
        optimizer=OriginalPSO(epoch=2, pop_size=8),
        surrogate=RandomForestSurrogate(n_estimators=16, random_state=13),
        initial_design_size=3,
        evaluation_budget=5,
        seed=13,
    ).fit(train, y_train, val, y_val)

    # Use a distinct persistent directory per trial for a real experiment.
    with TemporaryDirectory() as temp:
        directory = Path(temp)
        search.export_results(directory / "run.json")
        search.export_results(directory / "history.csv")
        summarize(directory)


# %%
# Read a saved run
# ----------------
#
# To analyze an existing experiment, call summarize with a directory containing your
# run.json and history.csv files.
if __name__ == "__main__":
    main()
