from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn


class CNN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        conv_layers: list[dict[str, int | bool]],
        fc_dims: list[int],
        output_dim: int,
        activation: str,
        dropout: float,
        input_size: tuple[int, int] = (28, 28),
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError("in_channels must be positive.")
        if output_dim <= 0:
            raise ValueError("output_dim must be positive.")
        if not conv_layers:
            raise ValueError("conv_layers must contain at least one layer.")
        if any(dim <= 0 for dim in fc_dims):
            raise ValueError("All fully connected dimensions must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        activation_factory = _activation_factory(activation)
        blocks: list[nn.Module] = []
        current_channels = in_channels

        for layer_config in conv_layers:
            out_channels = int(layer_config["out_channels"])
            kernel_size = int(layer_config.get("kernel_size", 3))
            stride = int(layer_config.get("stride", 1))
            padding = int(layer_config.get("padding", 0))
            pool = bool(layer_config.get("pool", False))

            blocks.append(
                nn.Conv2d(
                    in_channels=current_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                )
            )
            blocks.append(activation_factory())
            if pool:
                blocks.append(nn.MaxPool2d(kernel_size=2, stride=2))
            current_channels = out_channels

        self.conv_blocks = nn.Sequential(*blocks)
        flattened_dim = self._infer_flattened_dim(in_channels, input_size)

        fc_layers: list[nn.Module] = []
        previous_dim = flattened_dim
        for dim in fc_dims:
            fc_layers.append(nn.Linear(previous_dim, dim))
            fc_layers.append(activation_factory())
            if dropout > 0:
                fc_layers.append(nn.Dropout(p=dropout))
            previous_dim = dim
        fc_layers.append(nn.Linear(previous_dim, output_dim))
        self.fc_layers = nn.Sequential(*fc_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_blocks(x)
        x = torch.flatten(x, start_dim=1)
        return self.fc_layers(x)

    def get_num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def _infer_flattened_dim(self, in_channels: int, input_size: tuple[int, int]) -> int:
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, *input_size)
            output = self.conv_blocks(dummy)
            return int(output.reshape(1, -1).shape[1])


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
