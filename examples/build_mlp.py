"""
Decode and build an MLP
=======================

Inspect the search encoding and construct a network without training it.
"""

import numpy as np
import torch

from biosanas.architectures import MLPBuilder, TaskConfig
from biosanas.core import architecture_id
from biosanas.search_spaces import MLP, Layer, MLPSearchSpace


def main() -> None:
    space = MLPSearchSpace(
        n_hidden_layers=(1, 3),
        hidden_units=(8, 64),
        activations=("relu", "gelu", "tanh"),
        dropout=(0, 0.4),
    )
    print("Two reproducible samples", space.sample(2, np.random.default_rng(7)))

    # MLP contains active layers only. The output layer comes from TaskConfig.
    spec = MLP((Layer(32, "gelu", dropout=0.2, batch_norm=True), Layer(16, "tanh")))
    space.validate(spec)
    solution = space.encode(spec)
    print("Optimizer coordinates", solution)
    assert space.decode(solution) == spec

    # Coordinates are [depth, width, activation, dropout, BN, ...]. The last
    # four describe an unused third layer. Changing them cannot create a new ID.
    other = solution.copy()
    other[-4:] = 1
    assert architecture_id(space.decode(other)) == architecture_id(spec)
    features = space.features(spec).reshape(3, -1)
    print("Mask, width, dropout, BN and one-hot activations per slot", features, sep="\n")
    assert not features[2].any()

    # The builder emits logits. A binary classifier has one output while a
    # three-class classifier has three. Use eval() to turn off dropout for inspection.
    torch.manual_seed(7)
    builder = MLPBuilder()
    for classes in (0, 2, 3):
        task = TaskConfig(input_dim=5, n_classes=classes)
        network = builder.build(spec, task).eval()
        with torch.inference_mode():
            output = network(torch.zeros(4, task.input_dim))
        print("Classes", classes, "output shape", tuple(output.shape))
        assert output.shape == (4, task.output_dim)


# %%
# Read the tensor shapes
# ----------------------
#
# Changing the task metadata changes the output dimension while the decoded hidden
# layers stay fixed.
if __name__ == "__main__":
    main()
