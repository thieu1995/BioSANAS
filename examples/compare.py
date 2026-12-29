"""Compare random, conventional PSO, PSO + GP and PSO + RF at equal real cost limits."""

from mealpy.swarm_based.PSO import OriginalPSO
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from biosanas import ArchitectureSearch
from biosanas.evaluators import TorchEvaluator
from biosanas.search_spaces import MLPSearchSpace
from biosanas.surrogates import GaussianProcessSurrogate, RandomForestSurrogate

X, y = load_iris(return_X_y=True)
train, val, targets, labels = train_test_split(X, y, test_size=0.25, random_state=12, stratify=y)
space = MLPSearchSpace((1, 2), (8, 32))
pso = OriginalPSO(epoch=2, pop_size=8)
for name, optimizer, surrogate in [
    ("Random", None, None),
    ("PSO", pso, None),
    ("PSO + GP", pso, GaussianProcessSurrogate(random_state=42)),
    ("PSO + RF", pso, RandomForestSurrogate(n_estimators=16, random_state=42)),
]:
    nas = ArchitectureSearch(
        space,
        TorchEvaluator("classification", "CEL", epochs=4),
        optimizer=optimizer,
        surrogate=surrogate,
        initial_design_size=3,
        evaluation_budget=7,
        evaluations_per_iteration=2,
        seed=42,
    )
    nas.fit(train, targets, val, labels)
    print(
        name,
        "best validation CEL",
        nas.best_score_,
        "attempts",
        len(nas.history_),
        "convergence",
        [r.best_so_far for r in nas.history_],
    )
