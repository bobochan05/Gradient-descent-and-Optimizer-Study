from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        output_dim: int,
        activation: str,
        dropout: float,
    ) -> None:
        super().__init__()

        if input_dim <= 0:
            raise ValueError("input_dim must be positive.")
        if output_dim <= 0:
            raise ValueError("output_dim must be positive.")
        if any(hidden_dim <= 0 for hidden_dim in hidden_dims):
            raise ValueError("All hidden dimensions must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        activation_factory = _activation_factory(activation)
        layers: list[nn.Module] = []
        previous_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(previous_dim, hidden_dim))
            layers.append(activation_factory())
            if dropout > 0:
                layers.append(nn.Dropout(p=dropout))
            previous_dim = hidden_dim

        layers.append(nn.Linear(previous_dim, output_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.flatten(x, start_dim=1)
        return self.layers(x)

    def get_num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)


def _activation_factory(name: str) -> Callable[[], nn.Module]:
    normalized = name.lower()
    if normalized == "relu":
        return nn.ReLU
    if normalized == "tanh":
        return nn.Tanh
    if normalized == "sigmoid":
        return nn.Sigmoid
    if normalized == "leaky_relu":
        return nn.LeakyReLU

    raise ValueError(
        f"Unsupported activation '{name}'. "
        "Supported activations: relu, tanh, sigmoid, leaky_relu."
    )
