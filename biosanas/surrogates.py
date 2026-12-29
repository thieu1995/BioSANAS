"""Scikit-learn surrogates operating in signed objective units."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_array, check_X_y


class _Regressor:
    supports_uncertainty = True

    def __init__(self, model, *, scale_features, normalize_y):
        self.model = model
        self.scale_features = scale_features
        self.normalize_y = normalize_y

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Refit preprocessing and estimator on real observations only."""
        X, y = check_X_y(X, y, dtype=float, y_numeric=True)
        self.scaler_ = StandardScaler(with_mean=self.scale_features, with_std=self.scale_features)
        self.offset_ = float(y.mean()) if self.normalize_y else 0.0
        scale = float(y.std()) if self.normalize_y else 1.0
        self.scale_ = scale if scale > 1e-12 else 1.0
        self.model.fit(self.scaler_.fit_transform(X), (y - self.offset_) / self.scale_)
        return self

    def predict(self, X: np.ndarray, *, return_std: bool = False):
        """Return mean and, optionally, standard deviation in original loss units."""
        X = self.scaler_.transform(check_array(X, dtype=float))
        if not return_std:
            return self.model.predict(X) * self.scale_ + self.offset_
        mean, std = self._distribution(X)
        return mean * self.scale_ + self.offset_, std * self.scale_

    def predict_uncertainty(self, X: np.ndarray) -> np.ndarray:
        """Return one standard deviation per row, in signed objective units."""
        return self.predict(X, return_std=True)[1]

    def configuration(self) -> dict:
        """Return preprocessing settings and the underlying estimator parameters."""
        return {
            "scale_features": self.scale_features,
            "normalize_y": self.normalize_y,
            "model": self.model.get_params(deep=False),
        }


class GaussianProcessSurrogate(_Regressor):
    """GPR with posterior standard deviation and configurable diagonal noise.

    Parameters
    ----------
    scale_features : bool
        Standardize feature columns using the current archive.
    normalize_y : bool
        Standardize signed losses for fitting and undo the scaling on prediction.
    random_state : int
        Random seed passed to scikit-learn.
    alpha : float or array-like
        Noise variance added to the diagonal of the training kernel matrix.
    kernel : kernel object, optional
        Defaults to a Matérn kernel with fixed length scale and nu of 2.5.
    **kwargs
        Additional arguments to ``GaussianProcessRegressor``.
    """

    def __init__(
        self,
        *,
        scale_features=False,
        normalize_y=True,
        random_state=0,
        alpha=1e-6,
        kernel=None,
        **kwargs,
    ):
        if kernel is None:
            kernel = Matern(length_scale_bounds="fixed", nu=2.5)
        model = GaussianProcessRegressor(
            kernel=kernel, alpha=alpha, random_state=random_state, **kwargs
        )
        super().__init__(model, scale_features=scale_features, normalize_y=normalize_y)

    def _distribution(self, X):
        return self.model.predict(X, return_std=True)


class RandomForestSurrogate(_Regressor):
    """Random forest with a heuristic estimate of uncertainty.

    Parameters
    ----------
    n_estimators : int
        At least two trees. The population standard deviation of tree
        predictions measures disagreement and has no posterior calibration.
    scale_features : bool
        Standardize feature columns using the current archive.
    normalize_y : bool
        Standardize signed losses during fitting and restore original loss units.
    random_state : int
        Random seed passed to scikit-learn.
    **kwargs
        Additional arguments to ``RandomForestRegressor``.
    """

    def __init__(
        self, *, n_estimators=64, scale_features=False, normalize_y=True, random_state=0, **kwargs
    ):
        if type(n_estimators) is not int or n_estimators < 2:
            raise ValueError("At least two trees are required to estimate spread")
        model = RandomForestRegressor(
            n_estimators=n_estimators, random_state=random_state, **kwargs
        )
        super().__init__(model, scale_features=scale_features, normalize_y=normalize_y)

    def _distribution(self, X):
        X = np.asarray(X, dtype=np.float32)
        predictions = np.stack(
            [tree.predict(X, check_input=False) for tree in self.model.estimators_]
        )
        return predictions.mean(axis=0), predictions.std(axis=0)
