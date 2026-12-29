"""Verify CLI results independently of optimizer epoch counts."""

import json
from pathlib import Path
from runpy import run_path

import pytest
import torch

run = run_path(str(Path(__file__).resolve().parents[1] / "benchmarks" / "run.py"))["main"]


@pytest.fixture(autouse=True)
def restore_threads():
    n = torch.get_num_threads()
    yield
    torch.set_num_threads(n)


def test_paired_trials(tmp_path):
    run(
        [
            "--method",
            "all",
            "--dataset",
            "iris",
            "--device",
            "cpu",
            "--output-dir",
            str(tmp_path),
            "--trials",
            "2",
            "--trial-start",
            "4",
            "--optimizer",
            "OriginalGWO",
            "--surrogate",
            "RF",
            "--acquisition",
            "UCB",
            "--selection",
            "uncertainty",
            "--evaluation-budget",
            "4",
            "--initial-design-size",
            "2",
            "--optimizer-epochs",
            "1",
            "--epochs",
            "1",
            "--evaluate-test",
        ]
    )
    seeds = set()
    for directory in tmp_path.iterdir():
        trial = json.loads((directory / "trial.json").read_text())
        seeds.add(trial["search_seed"])
        assert trial["trial"] in [4, 5]
        indices = trial["train"] + trial["validation"] + trial["test"]
        assert sorted(indices) == list(range(150))
        test = json.loads((directory / "test.json").read_text())
        assert set(test) == {"random", "conventional", "assisted"}
        reports = {}
        for method in test:
            data = json.loads((directory / f"{method}.json").read_text())
            assert (directory / f"{method}.csv").is_file()
            assert data["configuration"]["seed"] == trial["search_seed"]
            assert data["counts"]["successful"] == data["counts"]["attempts"] == 4
            assert (data["counts"]["surrogate_predictions"] > 0) == (method == "assisted")
            reports[method] = [(r["identifier"], r["seed"], r["score"]) for r in data["history"]]
        assert reports["random"][:2] == reports["assisted"][:2]
    assert len(seeds) == 2


def test_preflight_all_methods(tmp_path):
    with pytest.raises(ValueError, match="incompatible"):
        run(
            [
                "--method",
                "all",
                "--dataset",
                "diabetes",
                "--acquisition",
                "UCB",
                "--output-dir",
                str(tmp_path),
            ]
        )
    assert not list(tmp_path.iterdir())
