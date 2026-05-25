from __future__ import annotations

from math import prod
from typing import Any

from torch import nn

from gradient_dynamics.models.cnn import CNN
from gradient_dynamics.models.deep_mlp import DeepMLP
from gradient_dynamics.models.mlp import MLP


def build_model(
    config: dict[str, Any],
    input_shape: tuple[int, ...],
    num_classes: int | None = None,
) -> nn.Module:
    model_config = config["model"]
    model_type = str(model_config.get("type", "mlp")).lower()
    output_dim = int(model_config.get("output_dim", num_classes or 0))
    if output_dim <= 0:
        raise ValueError("Model output_dim must be configured or provided by dataset metadata.")

    if model_type == "mlp":
        model = MLP(
            input_dim=int(model_config.get("input_dim", prod(input_shape))),
            hidden_dims=[int(dim) for dim in model_config.get("hidden_dims", [256, 128])],
            output_dim=output_dim,
            activation=str(model_config.get("activation", "relu")),
            dropout=float(model_config.get("dropout", 0.0)),
        )
    elif model_type == "deep_mlp":
        model = DeepMLP(
            input_dim=int(model_config.get("input_dim", prod(input_shape))),
            hidden_dims=[int(dim) for dim in model_config.get("hidden_dims", [512, 512, 256])],
            output_dim=output_dim,
            activation=str(model_config.get("activation", "relu")),
            dropout=float(model_config.get("dropout", 0.0)),
            use_batchnorm=bool(model_config.get("use_batchnorm", False)),
            use_residual=bool(model_config.get("use_residual", False)),
        )
    elif model_type == "cnn":
        if len(input_shape) != 3:
            raise ValueError(f"CNN expects input_shape=(channels, height, width), got {input_shape}.")
        model = CNN(
            in_channels=int(model_config.get("in_channels", input_shape[0])),
            conv_layers=list(model_config.get("conv_layers", [])),
            fc_dims=[int(dim) for dim in model_config.get("fc_dims", [128])],
            output_dim=output_dim,
            activation=str(model_config.get("activation", "relu")),
            dropout=float(model_config.get("dropout", 0.0)),
            input_size=(int(input_shape[1]), int(input_shape[2])),
        )
    else:
        raise ValueError(
            f"Unknown model type '{model_type}'. Supported types: mlp, cnn, deep_mlp."
        )

    num_parameters = _num_parameters(model)
    print(f"Model summary: type={model_type}, parameters={num_parameters:,}")
    return model


def _num_parameters(model: nn.Module) -> int:
    if hasattr(model, "get_num_parameters"):
        return int(model.get_num_parameters())
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
