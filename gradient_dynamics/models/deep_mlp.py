from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn


class DeepMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        output_dim: int,
        activation: str,
        dropout: float,
        use_batchnorm: bool,
        use_residual: bool,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim must be positive.")
        if output_dim <= 0:
            raise ValueError("output_dim must be positive.")
        if not hidden_dims:
            raise ValueError("hidden_dims must contain at least one layer.")
        if any(hidden_dim <= 0 for hidden_dim in hidden_dims):
            raise ValueError("All hidden dimensions must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        self.blocks = nn.ModuleList()
        self.use_residual = use_residual
        activation_factory = _activation_factory(activation)
        previous_dim = input_dim

        for hidden_dim in hidden_dims:
            self.blocks.append(
                _DeepMLPBlock(
                    input_dim=previous_dim,
                    output_dim=hidden_dim,
                    activation_factory=activation_factory,
                    dropout=dropout,
                    use_batchnorm=use_batchnorm,
                    use_residual=use_residual and previous_dim == hidden_dim,
                )
            )
            previous_dim = hidden_dim

        self.output_layer = nn.Linear(previous_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.flatten(x, start_dim=1)
        for block in self.blocks:
            x = block(x)
        return self.output_layer(x)

    def get_num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)


class _DeepMLPBlock(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        activation_factory: Callable[[], nn.Module],
        dropout: float,
        use_batchnorm: bool,
        use_residual: bool,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(input_dim, output_dim)]
        if use_batchnorm:
            layers.append(nn.BatchNorm1d(output_dim))
        layers.append(activation_factory())
        if dropout > 0:
            layers.append(nn.Dropout(p=dropout))

        self.layers = nn.Sequential(*layers)
        self.use_residual = use_residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.layers(x)
        if self.use_residual:
            output = output + x
        return output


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
