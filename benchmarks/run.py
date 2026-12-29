"""Run independent BioSANAS trials on bundled scikit-learn datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

import mealpy
import numpy as np
import torch
from sklearn import datasets
from sklearn.model_selection import train_test_split

from biosanas import ArchitectureSearch
from biosanas.acquisitions import (
    ExpectedImprovement,
    LowerConfidenceBound,
    PredictedFitness,
    ProbabilityImprovement,
    UpperConfidenceBound,
)
from biosanas.evaluators import TorchEvaluator
from biosanas.optimizers import MealpyAdapter
from biosanas.search_spaces import MLPSearchSpace
from biosanas.strategies import AcquisitionSelection, BestPredicted, DiverseSelection, MostUncertain
from biosanas.surrogates import GaussianProcessSurrogate, RandomForestSurrogate

SURROGATES = {"GP": GaussianProcessSurrogate, "RF": RandomForestSurrogate}
ACQUISITIONS = {
    "EI": ExpectedImprovement,
    "PI": ProbabilityImprovement,
    "LCB": LowerConfidenceBound,
    "UCB": UpperConfidenceBound,
    "predicted": PredictedFitness,
}
SELECTIONS = {
    "acquisition": AcquisitionSelection,
    "predicted": BestPredicted,
    "uncertainty": MostUncertain,
    "diverse": DiverseSelection,
}
METHODS = ("random", "conventional", "assisted")


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument(
        "--dataset", choices=("breast_cancer", "iris", "wine", "diabetes"), default="breast_cancer"
    )
    p.add_argument("--method", choices=(*METHODS, "all"), default="assisted")
    p.add_argument("--optimizer", default="PSO", help="MEALPY class name or suffix of Original...")
    p.add_argument("--optimizer-epochs", type=int, default=5)
    p.add_argument("--pop-size", type=int, default=10)
    p.add_argument(
        "--optimizer-kwargs", type=json.loads, default={}, help="extra constructor options as JSON"
    )
    p.add_argument("--surrogate", choices=SURROGATES, default="GP")
    p.add_argument("--acquisition", choices=ACQUISITIONS, default="EI")
    p.add_argument("--selection", choices=SELECTIONS, default="acquisition")
    p.add_argument("--metric", help="Permetrics objective, defaults to AS or RMSE")
    p.add_argument("--report", nargs="*", default=[], help="additional Permetrics short names")
    p.add_argument("--evaluation-budget", type=int, default=20)
    p.add_argument("--optimizer-budget", type=int)
    p.add_argument("--calls-per-iteration", type=int, default=1000)
    p.add_argument("--initial-design-size", type=int, default=5)
    p.add_argument("--evaluations-per-iteration", type=int, default=2)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--patience", type=int)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--device", default="auto")
    p.add_argument("--fast", action="store_true", help="disable deterministic algorithms")
    p.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    p.add_argument(
        "--evaluate-test",
        action="store_true",
        help="score each selected model on the held-out test set",
    )
    p.add_argument("--trials", type=int, default=1)
    p.add_argument(
        "--trial-start", type=int, default=0, help="first zero-based trial index for job arrays"
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    args = p.parse_args(argv)
    if min(args.threads, args.trials) < 1 or min(args.seed, args.trial_start) < 0:
        p.error("threads/trials must be positive and seed/trial-start nonnegative")
    if not isinstance(args.optimizer_kwargs, dict):
        p.error("--optimizer-kwargs must be a JSON object")
    return args


def split_indices(y, task, seed):
    """Deterministic 60/20/20 split, stratified for classifiers."""
    labels = y if task == "classification" else None
    train, held = train_test_split(
        np.arange(len(y)), test_size=0.4, random_state=seed, stratify=labels
    )
    val, test = train_test_split(
        held, test_size=0.5, random_state=seed, stratify=None if labels is None else labels[held]
    )
    return train, val, test


def make_search(args, method, task, seed):
    evaluator = TorchEvaluator(
        task,
        metric=args.metric,
        reporting_metrics=args.report,
        epochs=args.epochs,
        device=args.device,
        deterministic=not args.fast,
        patience=args.patience,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        measure_inference=True,
    )
    options = {}
    if method != "random":
        registry = mealpy.get_all_optimizers(verbose=False)
        cls = registry.get(args.optimizer) or registry.get("Original" + args.optimizer)
        if cls is None:
            raise ValueError(f"Unknown optimizer {args.optimizer!r}. Use a MEALPY class name.")
        parameters = {
            "epoch": args.optimizer_epochs,
            "pop_size": args.pop_size,
            **args.optimizer_kwargs,
        }
        options.update(
            optimizer=MealpyAdapter(cls, **parameters), optimizer_budget=args.optimizer_budget
        )
    if method == "assisted":
        options.update(
            surrogate=SURROGATES[args.surrogate](random_state=seed),
            acquisition=ACQUISITIONS[args.acquisition](),
            selection_strategy=SELECTIONS[args.selection](),
        )
    return ArchitectureSearch(
        MLPSearchSpace(),
        evaluator,
        seed=seed,
        evaluation_budget=args.evaluation_budget,
        initial_design_size=args.initial_design_size,
        evaluations_per_iteration=args.evaluations_per_iteration,
        calls_per_iteration=args.calls_per_iteration,
        **options,
    )


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    task = "regression" if args.dataset == "diabetes" else "classification"
    kwargs = {"scaled": False} if task == "regression" else {}
    X, y = getattr(datasets, "load_" + args.dataset)(return_X_y=True, **kwargs)
    methods = METHODS if args.method == "all" else (args.method,)
    for trial in range(args.trial_start, args.trial_start + args.trials):
        split_seed, search_seed = map(
            int, np.random.SeedSequence([args.seed, trial]).generate_state(2)
        )
        train, val, test = split_indices(y, task, split_seed)
        # Validate every requested method before training any candidate.
        searches = {m: make_search(args, m, task, search_seed) for m in methods}
        args.output_dir.mkdir(parents=True, exist_ok=True)
        folder = Path(
            mkdtemp(prefix=f"{args.dataset}-{args.seed}-{trial:04d}-", dir=args.output_dir)
        )
        metadata = {
            "dataset": args.dataset,
            "base_seed": args.seed,
            "trial": trial,
            "split_seed": split_seed,
            "search_seed": search_seed,
            "threads": args.threads,
            "train": train.tolist(),
            "validation": val.tolist(),
            "test": test.tolist(),
        }
        (folder / "trial.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        for method, search in searches.items():
            search.fit(X[train], y[train], X[val], y[val])
            search.export_results(folder / f"{method}.csv")
            results = search.get_results()
            (folder / f"{method}.json").write_text(
                json.dumps(results, indent=2, allow_nan=False), encoding="utf-8"
            )
            counts = results["counts"]
            print(
                f"{folder} {method} score={search.best_score_} attempts={counts['attempts']} "
                f"predictions={counts['surrogate_predictions']} seconds={results['runtime_seconds']:.3f} "
                f"parameters={results['best']['parameters'] if results['best'] else None} "
                f"stop={search.termination_}",
                flush=True,
            )
            if search.best_score_ is None:
                raise RuntimeError(f"No successful evaluations. See {folder}/{method}.json")
        if args.evaluate_test:
            metrics = {method: s.evaluate(X[test], y[test]) for method, s in searches.items()}
            (folder / "test.json").write_text(
                json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8"
            )


if __name__ == "__main__":
    main()
