"""PyTorch architecture builders for supervised tabular learning."""

from dataclasses import dataclass

from torch import nn

from .search_spaces import MLP

_ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
    "sigmoid": nn.Sigmoid,
    "elu": nn.ELU,
}


@dataclass(frozen=True)
class TaskConfig:
    """One output for regression/binary logits, K logits for K > 2 classes."""

    input_dim: int
    n_classes: int = 0

    def __post_init__(self):
        if self.input_dim < 1 or self.n_classes < 0 or self.n_classes == 1:
            raise ValueError("Invalid feature or class count")

    @property
    def output_dim(self) -> int:
        return self.n_classes if self.n_classes > 2 else 1


class MLPBuilder:
    """Construct a network with raw output units for numerically stable losses."""

    def build(self, architecture: MLP, task_config: TaskConfig) -> nn.Sequential:
        modules = []
        width = task_config.input_dim
        if not architecture.layers:
            raise ValueError("MLP requires at least one hidden layer")
        for layer in architecture.layers:
            if (
                layer.units < 1
                or layer.activation not in _ACTIVATIONS
                or not 0 <= layer.dropout < 1
            ):
                raise ValueError(f"Invalid layer {layer!r}")
            modules.append(nn.Linear(width, layer.units))
            if layer.batch_norm:
                modules.append(nn.BatchNorm1d(layer.units))
            modules.append(_ACTIVATIONS[layer.activation]())
            if layer.dropout:
                modules.append(nn.Dropout(layer.dropout))
            width = layer.units
        modules.append(nn.Linear(width, task_config.output_dim))
        return nn.Sequential(*modules)
