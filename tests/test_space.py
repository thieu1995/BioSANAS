import numpy as np
import pytest

from biosanas.search_spaces import MLP, Layer, MLPSearchSpace


def test_round_trip_and_sampling():
    space = MLPSearchSpace((1, 4), (2, 9), ["gelu", "silu"], (0.1, 0.6))
    samples = space.sample(80, np.random.default_rng(1))
    assert samples == space.sample(80, np.random.default_rng(1))
    assert {len(a.layers) for a in samples} == {1, 2, 3, 4}
    for a in samples:
        assert space.decode(space.encode(a)) == a
    assert space.decode(np.ones(space.dimensions)).layers[-1] == Layer(9, "silu", 0.6, True)


def test_inactive_variables_and_one_hot():
    space = MLPSearchSpace((1, 2), (4, 4), ("relu", "tanh"), (0, 0), False)
    assert space.size == 6
    x = np.zeros(space.dimensions)
    a = space.decode(x)
    x[4:] = 1
    assert space.decode(x) == a
    np.testing.assert_array_equal(space.features(a), [1, 0.5, 0, 0, 1, 0] + [0] * 6)
    x[2] = 1
    b = space.decode(x)
    assert a != b
    np.testing.assert_array_equal(space.features(b), [1, 0.5, 0, 0, 0, 1] + [0] * 6)
    with pytest.raises(ValueError):
        space.encode(MLP((Layer(4, batch_norm=True),)))
    with pytest.raises(ValueError):
        space.decode([np.nan] * space.dimensions)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_hidden_layers": (0, 1)},
        {"hidden_units": (3, 1)},
        {"dropout": (0.5, 1)},
        {"activations": []},
        {"activations": ["bad"]},
        {"activations": ["relu", "relu"]},
    ],
)
def test_invalid_bounds(kwargs):
    with pytest.raises(ValueError):
        MLPSearchSpace(**kwargs)
