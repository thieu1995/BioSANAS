import numpy as np
import pytest
from mealpy.swarm_based.GWO import OriginalGWO
from mealpy.swarm_based.PSO import OriginalPSO

from biosanas.optimizers import MealpyAdapter


@pytest.mark.parametrize("mode", ["instance", "class", "factory"])
def test_mealpy_adapter(mode):
    options = dict(epoch=2, pop_size=6)
    if mode == "instance":
        original = OriginalPSO(**options)
        adapter = MealpyAdapter(original)
    elif mode == "class":
        adapter = MealpyAdapter(OriginalGWO, **options)
    else:
        adapter = MealpyAdapter(lambda: OriginalPSO(**options))

    def run():
        xs = []

        def f(x):
            xs.append(x.copy())
            return float(x @ x)

        adapter.minimize(f, dimensions=3, seed=7)
        return np.array(xs)

    x = run()
    assert len(x) >= 6 and np.all((0 <= x) & (x <= 1))
    np.testing.assert_array_equal(x, run())
    if mode == "instance":
        assert original.problem is None


def test_bad_factory():
    with pytest.raises(TypeError):
        MealpyAdapter(lambda: None)
