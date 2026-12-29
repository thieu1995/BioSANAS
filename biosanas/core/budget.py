"""Hard limits on attempted training and cheap objective calls."""

from dataclasses import dataclass


def positive(value: int, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass
class Budget:
    """Track real attempts independently from optimizer callbacks.

    ``evaluation_budget`` caps all real attempts. Optional ``optimizer_budget``
    caps objective calls across solves, including duplicate proposals.
    Prediction, acquisition and fit counters are diagnostics and consume no
    training attempts."""

    evaluation_budget: int
    optimizer_budget: int | None = None
    attempts: int = 0
    successful: int = 0
    optimizer_calls: int = 0
    surrogate_predictions: int = 0
    acquisition_evaluations: int = 0
    surrogate_fits: int = 0

    def __post_init__(self):
        positive(self.evaluation_budget, "evaluation_budget")
        if self.optimizer_budget is not None:
            positive(self.optimizer_budget, "optimizer_budget")

    @property
    def remaining(self) -> int:
        """Number of real attempts still available."""
        return self.evaluation_budget - self.attempts

    @property
    def optimizer_exhausted(self) -> bool:
        """Whether the global callback limit has been reached."""
        return self.optimizer_budget is not None and self.optimizer_calls >= self.optimizer_budget

    def reserve(self) -> None:
        """Charge one training attempt even if the evaluator subsequently raises."""
        if self.remaining <= 0:
            raise RuntimeError("Real evaluation budget exhausted")
        self.attempts += 1
