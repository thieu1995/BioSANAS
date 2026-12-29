"""Mixed-variable, conditional MLP search space."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real

import numpy as np

from .interfaces import BaseSearchSpace

ACTIVATIONS = ("relu", "gelu", "tanh", "silu", "sigmoid", "elu")


@dataclass(frozen=True)
class Layer:
    """One active hidden layer.

    Choose a positive width in ``units`` and a supported ``activation``.
    Batch normalization runs before activation. Dropout runs afterwards
    with probability in [0, 1)."""

    units: int
    activation: str = "relu"
    dropout: float = 0.0
    batch_norm: bool = False


@dataclass(frozen=True)
class MLP:
    """Tuple of active hidden layers, ordered from input to output.

    For example, ``MLP((Layer(32), Layer(16, "gelu")))`` specifies two
    hidden layers. The builder infers the output layer from task metadata."""

    layers: tuple[Layer, ...]


def _bounds(pair, name, *, continuous=False):
    low, high = pair
    if continuous:
        valid = all(isinstance(v, Real) and not isinstance(v, bool) for v in pair)
        valid = valid and 0 <= low <= high < 1
    else:
        valid = all(type(v) is int for v in pair) and 1 <= low <= high
    if not valid:
        raise ValueError(f"Invalid {name} bounds {pair!r}")
    return low, high


def _bin(x: float, n: int) -> int:
    return min(int(x * n), n - 1)


class MLPSearchSpace(BaseSearchSpace):
    """Search an MLP with one unit-cube depth code and four codes per layer.

    Parameters
    ----------
    n_hidden_layers, hidden_units : pair of int
        Inclusive positive integer bounds.
    activations : sequence of str
        Unique choices from relu, gelu, tanh, silu, sigmoid and elu.
    dropout : pair of float
        Per-layer probability interval. Equal endpoints fix the rate.
    batch_normalization : bool
        If enabled, search the on/off choice independently per active layer.
    """

    def __init__(
        self,
        n_hidden_layers: tuple[int, int] = (1, 3),
        hidden_units: tuple[int, int] = (16, 128),
        activations: Sequence[str] = ("relu", "gelu", "tanh"),
        dropout: tuple[float, float] = (0.0, 0.5),
        batch_normalization: bool = True,
    ):
        self.n_hidden_layers = _bounds(n_hidden_layers, "n_hidden_layers")
        self.hidden_units = _bounds(hidden_units, "hidden_units")
        self.dropout = _bounds(dropout, "dropout", continuous=True)
        self.activations = tuple(activations)
        if not self.activations or not set(self.activations).issubset(ACTIVATIONS):
            raise ValueError(f"Choose at least one activation from {ACTIVATIONS}")
        if len(set(self.activations)) != len(self.activations):
            raise ValueError("Activation names must be unique")
        if not isinstance(batch_normalization, bool):
            raise ValueError("batch_normalization must be boolean")
        self.batch_normalization = batch_normalization
        low, high = self.n_hidden_layers
        self.dimensions = 1 + 4 * high
        self._depths = high - low + 1
        self._widths = self.hidden_units[1] - self.hidden_units[0] + 1
        if self.dropout[0] == self.dropout[1]:
            options = self._widths * len(self.activations) * (2 if batch_normalization else 1)
            self.size = sum(options**i for i in range(low, high + 1))

    def configuration(self) -> dict:
        """Return the original search bounds and allowed categorical choices."""
        return {
            key: getattr(self, key)
            for key in (
                "n_hidden_layers",
                "hidden_units",
                "activations",
                "dropout",
                "batch_normalization",
            )
        }

    def validate(self, architecture: MLP) -> None:
        """Raise ``ValueError`` if any active layer or depth violates the bounds."""
        if not isinstance(architecture, MLP) or not isinstance(architecture.layers, tuple):
            raise ValueError("Expected MLP with a tuple of Layer specifications")
        if not self.n_hidden_layers[0] <= len(architecture.layers) <= self.n_hidden_layers[1]:
            raise ValueError("Depth out of bounds")
        for layer in architecture.layers:
            if not isinstance(layer, Layer) or type(layer.units) is not int:
                raise ValueError("Each layer must specify an integer width")
            if not self.hidden_units[0] <= layer.units <= self.hidden_units[1]:
                raise ValueError("Width out of bounds")
            if layer.activation not in self.activations:
                raise ValueError("Invalid activation")
            if (
                not isinstance(layer.dropout, Real)
                or not self.dropout[0] <= layer.dropout <= self.dropout[1]
            ):
                raise ValueError("Dropout out of bounds")
            if type(layer.batch_norm) is not bool or (
                layer.batch_norm and not self.batch_normalization
            ):
                raise ValueError("Invalid batch normalization choice")

    def canonicalize(self, architecture: MLP) -> MLP:
        """Validate and round dropout rates to twelve decimal places within bounds."""
        self.validate(architecture)
        lo, hi = self.dropout
        # Stabilize float encode/decode round trips at 12 decimal places.
        return MLP(
            tuple(
                Layer(
                    layer.units,
                    layer.activation,
                    float(min(hi, max(lo, round(layer.dropout, 12)))),
                    layer.batch_norm,
                )
                for layer in architecture.layers
            )
        )

    def decode(self, solution: np.ndarray) -> MLP:
        """Decode a unit vector, ignoring all blocks past the chosen depth."""
        x = np.asarray(solution, dtype=float)
        if x.shape != (self.dimensions,) or not np.all((x >= 0) & (x <= 1)):
            raise ValueError(f"Expected {self.dimensions} coordinates in [0, 1]")
        depth = self.n_hidden_layers[0] + _bin(x[0], self._depths)
        lo, hi = self.dropout
        layers = []
        for width, activation, rate, norm in x[1:].reshape(-1, 4)[:depth]:
            layers.append(
                Layer(
                    self.hidden_units[0] + _bin(width, self._widths),
                    self.activations[_bin(activation, len(self.activations))],
                    float(lo + rate * (hi - lo)),
                    self.batch_normalization and bool(norm >= 0.5),
                )
            )
        return self.canonicalize(MLP(tuple(layers)))

    def encode(self, architecture: MLP) -> np.ndarray:
        """Map discrete choices to bin centers and zero all inactive layer blocks."""
        layers = self.canonicalize(architecture).layers
        x = np.zeros(self.dimensions)
        x[0] = (len(layers) - self.n_hidden_layers[0] + 0.5) / self._depths
        lo, hi = self.dropout
        for row, layer in zip(x[1:].reshape(-1, 4), layers, strict=False):
            row[:] = (
                (layer.units - self.hidden_units[0] + 0.5) / self._widths,
                (self.activations.index(layer.activation) + 0.5) / len(self.activations),
                (layer.dropout - lo) / (hi - lo) if hi > lo else 0,
                0.75 if layer.batch_norm else 0.25,
            )
        return x

    def features(self, architecture: MLP) -> np.ndarray:
        """Return surrogate features with a separate block for each possible layer.

        Each block contains an activity bit, encoded width and dropout,
        a batch normalization bit and a one-hot activation vector. All entries
        for an inactive layer are zero.
        """
        x = self.encode(architecture)
        rows = np.zeros((self.n_hidden_layers[1], 4 + len(self.activations)))
        for i, layer in enumerate(architecture.layers):
            rows[i, :4] = (1, x[1 + 4 * i], x[3 + 4 * i], layer.batch_norm)
            rows[i, 4 + self.activations.index(layer.activation)] = 1
        return rows.ravel()
