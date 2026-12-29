import numpy as np
import pytest
from scipy.stats import norm

from biosanas.acquisitions import (
    ExpectedImprovement,
    LowerConfidenceBound,
    PredictedFitness,
    ProbabilityImprovement,
    UpperConfidenceBound,
)
from biosanas.interfaces import Candidate
from biosanas.strategies import AcquisitionSelection, BestPredicted, DiverseSelection, MostUncertain
from biosanas.surrogates import GaussianProcessSurrogate, RandomForestSurrogate


@pytest.mark.parametrize("model", [GaussianProcessSurrogate, RandomForestSurrogate])
@pytest.mark.parametrize("scale", [True, False])
def test_distribution(model, scale):
    X = np.arange(8).reshape(-1, 1)
    y = 100 + np.square(X.ravel())
    a = model(scale_features=scale, random_state=7).fit(X, y)
    mean, std = a.predict(X, return_std=True)
    np.testing.assert_allclose(a.predict(X), mean)
    assert np.all(np.isfinite(std)) and np.all(std >= 0) and mean[-1] > mean[0]
    np.testing.assert_allclose(
        std, model(scale_features=scale, random_state=7).fit(X, y).predict_uncertainty(X)
    )
    np.testing.assert_allclose(a.fit(np.ones((2, 1)), [12, 12]).predict(X), 12)
    with pytest.raises(ValueError):
        a.fit(X, [np.nan] * 8)


def test_acquisitions():
    ei, pi = ExpectedImprovement(0.5), ProbabilityImprovement(0.5)
    assert ei(1, 2, 3.5) == pytest.approx(-2 * (norm.cdf(1) + norm.pdf(1)))
    assert pi(1, 2, 3.5) == pytest.approx(-norm.cdf(1))
    for std in (0, 1e-15):
        assert ei(1, std, 2) == -0.5 and pi(1, std, 2) == -1
        assert ei(2, std, 2) == 0 and pi(1.5, std, 2) == 0
    assert PredictedFitness()(-2, None, 0) == -2
    assert LowerConfidenceBound(2)(3, 0.5, 2) == 2
    assert UpperConfidenceBound(2)(-3, 0.5, -2) == -4
    with pytest.raises(ValueError):
        ei(0, None, 1)
    with pytest.raises(ValueError):
        ProbabilityImprovement(-1)
    with pytest.raises(ValueError):
        UpperConfidenceBound(np.nan)


def test_batch_strategies():
    pool = [
        Candidate("a", np.array([0]), 0, 0.1, 0),
        Candidate("b", np.array([1]), -1, 0.3, 1),
        Candidate("c", np.array([9]), 1, 0.2, 2),
    ]
    assert AcquisitionSelection().select(pool, 2) == ["a", "b"]
    assert BestPredicted().select(pool, 2) == ["b", "a"]
    assert MostUncertain().select(pool, 2) == ["b", "c"]
    assert DiverseSelection().select(pool, 2) == ["a", "c"]
