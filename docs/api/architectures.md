# Search spaces and architectures

[API index](README.md) · [Inspect a network](https://biosanas.readthedocs.io/en/latest/auto_examples/build_mlp.html) · [Custom spaces](../extensions.md)

## Layer

[Signature and docstring](https://biosanas.readthedocs.io/en/latest/generated/biosanas.search_spaces.Layer.html)

`biosanas.search_spaces.Layer(units, activation="relu", dropout=0.0, batch_norm=False)`
is a frozen specification for one hidden layer. Use a positive integer width,
a supported activation, dropout in `[0, 1)` and a boolean normalization flag.

## MLP

[Signature and docstring](https://biosanas.readthedocs.io/en/latest/generated/biosanas.search_spaces.MLP.html)

`biosanas.search_spaces.MLP(layers)` stores a tuple of active `Layer` objects
in forward order. A single hidden layer requires a one-element tuple, for
example `MLP((Layer(16),))`. Input and output sizes come from the dataset.

## MLPSearchSpace

[Signature and docstring](https://biosanas.readthedocs.io/en/latest/generated/biosanas.search_spaces.MLPSearchSpace.html)

Depth and width are inclusive positive integer pairs. A fixed value uses equal
bounds. Choose a nonempty, unique subset of `relu`, `gelu`, `tanh`, `silu`,
`sigmoid` and `elu`. The dropout interval must be ordered and end below one.
`batch_normalization=True` permits the layer to choose either state. False
fixes all flags to off.

```python
import numpy as np
from biosanas.search_spaces import Layer, MLP, MLPSearchSpace

space = MLPSearchSpace((1, 2), (8, 9), ("relu", "tanh"), (0.0, 0.0), False)
spec = MLP((Layer(8, "tanh"),))
space.validate(spec)
vector = space.encode(spec)
assert space.dimensions == 9
assert space.size == 20  # 4 one-layer choices and 4 x 4 two-layer choices
vector[-4:] = 1.0
assert space.decode(vector) == spec  # The second layer is inactive.
assert space.features(spec).shape == (12,)
print(space.sample(2, np.random.default_rng(17)))
```

| Attribute or call | Contract |
| --- | --- |
| `dimensions` | One depth coordinate plus four per possible layer |
| `size` | Exact cardinality for fixed dropout. Otherwise `None`. |
| `sample(n_samples, rng)` | List of decoded MLPs drawn with replacement using a NumPy generator |
| `validate(architecture)` | Returns `None` or raises `ValueError` if any choice violates the bounds |
| `canonicalize(architecture)` | Validates and stabilizes dropout to twelve decimal places within bounds |
| `encode(architecture)` | One unit-cube representative of shape `(dimensions,)` with unused positions zeroed |
| `decode(solution)` | Active `MLP` from a finite vector of exactly `dimensions` coordinates in `[0, 1]` |
| `features(architecture)` | Flat array with `max_depth * (4 + n_activations)` entries |
| `configuration()` | Constructor choices suitable for reporting |

Each feature block contains activity, normalized width, normalized dropout,
batch normalization and the activation's one-hot vector. Inactive blocks are
zero. See [encoding and identity](../method.md#one-observation-per-canonical-architecture).

## TaskConfig

[Signature and docstring](https://biosanas.readthedocs.io/en/latest/generated/biosanas.architectures.TaskConfig.html)

`biosanas.architectures.TaskConfig(input_dim, n_classes=0)` holds dataset
dimensions. Use positive `input_dim` and zero, two or more classes.
`output_dim` equals one for regression and binary classification and equals
the class count for multiclass problems. The evaluator infers these values.

## MLPBuilder

[Signature and docstring](https://biosanas.readthedocs.io/en/latest/generated/biosanas.architectures.MLPBuilder.html)

`biosanas.architectures.MLPBuilder().build(architecture, task_config)` returns
a fresh `torch.nn.Sequential`. Each block applies linear transformation,
optional batch normalization, activation and optional dropout. The last layer
is linear. Apply sigmoid or softmax only when producing probabilities.

```python
import torch
from biosanas.architectures import MLPBuilder, TaskConfig

task = TaskConfig(input_dim=4, n_classes=3)
network = MLPBuilder().build(spec, task)
network.eval()
with torch.inference_mode():
    logits = network(torch.zeros(2, 4))
    probabilities = logits.softmax(dim=1)
assert probabilities.shape == (2, 3)
```

The builder creates untrained parameters. For a real evaluation use
[TorchEvaluator](evaluation.md#torchevaluator).
