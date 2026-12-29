"""Thin, serial MEALPY adapter for fresh bounded minimizations."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import Any

import numpy as np
from mealpy import FloatVar, Optimizer

from .interfaces import BaseOptimizer

OptimizerSource = BaseOptimizer | Optimizer | Callable[..., Optimizer]


class MealpyAdapter:
    """Adapt a MEALPY instance, class or factory to the BioSANAS unit cube.

    Instance prototypes are copied for each solve. Classes and factories receive
    the supplied keyword arguments once to create the prototype. Supply a
    freshly configured, deepcopy-compatible optimizer.
    """

    def __init__(self, optimizer: Optimizer | Callable[..., Optimizer], **kwargs: Any):
        if isinstance(optimizer, Optimizer):
            if kwargs:
                raise ValueError("Pass optimizer options to the instance constructor")
            prototype = optimizer
        elif callable(optimizer):
            prototype = optimizer(**kwargs)
        else:
            raise TypeError("Expected a MEALPY optimizer, class or factory")
        if not isinstance(prototype, Optimizer) or type(prototype) is Optimizer:
            raise TypeError("A factory must return a concrete MEALPY optimizer")
        self.prototype = deepcopy(prototype)

    def minimize(
        self, objective: Callable[[np.ndarray], float], *, dimensions: int, seed: int
    ) -> None:
        """Observe candidates only via public objective calls, including initialization."""
        problem = {
            "bounds": FloatVar(lb=(0.0,) * dimensions, ub=(1.0,) * dimensions, name="codes"),
            "obj_func": objective,
            "minmax": "min",
            "log_to": None,
        }
        deepcopy(self.prototype).solve(problem, mode="single", seed=seed)

    def configuration(self) -> dict:
        """Return the prototype class and MEALPY parameters for the run report."""
        return {
            "class": type(self.prototype).__name__,
            "parameters": self.prototype.get_parameters(),
        }


def as_optimizer(optimizer: OptimizerSource) -> BaseOptimizer:
    """Keep custom adapters independent of MEALPY's optimizer hierarchy."""
    if not isinstance(optimizer, type) and callable(getattr(optimizer, "minimize", None)):
        return optimizer
    return MealpyAdapter(optimizer)
