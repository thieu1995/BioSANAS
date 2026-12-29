"""Acquisitions return costs to minimize, with the objective converted to loss."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, pi, sqrt

from scipy.special import ndtr

_TOL = 1e-12


def _deviation(std: float | None) -> float:
    if std is None or not isfinite(std) or std < 0:
        raise ValueError("A finite nonnegative predictive standard deviation is required")
    return std


class PredictedFitness:
    """Minimize the predicted loss."""

    requires_uncertainty = False

    def __call__(self, mean, std, best):
        """Return the predicted signed loss without requiring uncertainty."""
        return mean


@dataclass(frozen=True)
class _Improvement:
    xi: float = 0.0
    requires_uncertainty = True

    def __post_init__(self):
        if not isfinite(self.xi) or self.xi < 0:
            raise ValueError("xi must be finite and nonnegative")

    def configuration(self) -> dict:
        """Return the nonnegative improvement margin in loss units."""
        return {"xi": self.xi}


class ExpectedImprovement(_Improvement):
    """Negative Gaussian expected improvement with improvement margin xi."""

    def __call__(self, mean, std, best):
        """Return negative expected gain beyond ``best - xi``.

        For negligible standard deviation this is the negative positive
        part of ``best - mean - xi``.
        """
        sigma = _deviation(std)
        gain = best - mean - self.xi
        if sigma <= _TOL:
            return -max(gain, 0.0)
        z = gain / sigma
        improvement = gain * ndtr(z) + sigma * exp(-0.5 * z * z) / sqrt(2 * pi)
        return -max(0.0, float(improvement))


class ProbabilityImprovement(_Improvement):
    """Negative probability of a strict improvement larger than xi."""

    def __call__(self, mean, std, best):
        """Return negative Gaussian probability of loss below ``best - xi``.

        With negligible deviation, return -1 for a strict improvement and
        zero otherwise.
        """
        sigma = _deviation(std)
        gain = best - mean - self.xi
        if sigma <= _TOL:
            return -float(gain > 0)
        return -float(ndtr(gain / sigma))


@dataclass(frozen=True)
class _ConfidenceBound:
    kappa: float = 2.0
    requires_uncertainty = True

    def __post_init__(self):
        if not isfinite(self.kappa) or self.kappa < 0:
            raise ValueError("kappa must be finite and nonnegative")

    def configuration(self) -> dict:
        """Return the nonnegative multiplier on predictive standard deviation."""
        return {"kappa": self.kappa}

    def __call__(self, mean, std, best):
        """Subtract ``kappa`` standard deviations from the predicted signed loss."""
        return mean - self.kappa * _deviation(std)


class LowerConfidenceBound(_ConfidenceBound):
    """Minimize the lower bound of a minimization metric."""

    direction = "min"


class UpperConfidenceBound(_ConfidenceBound):
    """Maximize the upper bound of a maximization metric via its negative."""

    direction = "max"
