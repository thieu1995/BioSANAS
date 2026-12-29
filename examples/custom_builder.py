"""
Supply a custom PyTorch builder
===============================

Insert layer normalization into a fixed family of MLPs and reuse the training loop.
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from torch import nn

from biosanas import ArchitectureSearch
from biosanas.architectures import TaskConfig
from biosanas.evaluators import TorchEvaluator
from biosanas.search_spaces import MLP, MLPSearchSpace


class NormalizedMLP:
    """Satisfy the BaseArchitectureBuilder protocol with one build method."""

    def build(self, architecture: MLP, task_config: TaskConfig) -> nn.Sequential:
        # Start from new weights for every candidate. Share only the building rule.
        modules = []
        inputs = task_config.input_dim
        for layer in architecture.layers:
            if layer.activation != "relu" or layer.batch_norm or layer.dropout:
                raise ValueError("This builder supports ReLU layers without BatchNorm or dropout")
            modules.extend([nn.Linear(inputs, layer.units), nn.LayerNorm(layer.units), nn.ReLU()])
            inputs = layer.units

        # Return raw logits of shape (batch, output_dim). TorchEvaluator
        # applies the appropriate loss and converts logits to probabilities.
        modules.append(nn.Linear(inputs, task_config.output_dim))
        return nn.Sequential(*modules)


def main() -> None:
    X, y = load_iris(return_X_y=True)
    train, val, y_train, y_val = train_test_split(X, y, stratify=y, random_state=16)
    # Search only the choices implemented by build(). This prevents unused
    # switches from creating distinct IDs for equivalent networks.
    space = MLPSearchSpace(
        (1, 3), (8, 32), activations=("relu",), dropout=(0, 0), batch_normalization=False
    )
    evaluator = TorchEvaluator(
        "classification", metric="CEL", epochs=4, device="cpu", builder=NormalizedMLP()
    )
    search = ArchitectureSearch(space, evaluator, evaluation_budget=4, seed=8)
    search.fit(train, y_train, val, y_val)
    print("Lowest validation cross-entropy", search.best_score_)
    print(search.best_model_.network)
    print("Validation probabilities", search.predict_proba(val[:2]))
    # Custom builders need their own persistence format. The built-in save()
    # and TorchPredictor.load() pair reconstructs only the standard MLP.


# %%
# Inspect the trained module
# --------------------------
#
# Look for LayerNorm after each hidden linear transformation and three probabilities
# for each row.
if __name__ == "__main__":
    main()
