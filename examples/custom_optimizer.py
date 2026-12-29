"""Use any compatible MEALPY class or factory for a conventional search."""

from custom_space import Distance, Grid
from mealpy.swarm_based.GWO import OriginalGWO

from biosanas import ArchitectureSearch
from biosanas.optimizers import MealpyAdapter


def make_gwo():
    return OriginalGWO(epoch=2, pop_size=8)


for optimizer in [MealpyAdapter(OriginalGWO, epoch=2, pop_size=8), make_gwo]:
    search = ArchitectureSearch(
        Grid(), Distance(), optimizer=optimizer, evaluation_budget=16, seed=7
    ).fit()
    print(search.best_architecture_, search.best_score_)
