from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch


def build_optimizer(
    name: str,
    model_parameters: Iterable[torch.nn.Parameter],
    config: dict[str, Any],
) -> torch.optim.Optimizer:
    normalized = name.lower()
    learning_rate = float(config.get("learning_rate", config.get("lr", 0.001)))
    weight_decay = float(config.get("weight_decay", 0.0))

    if normalized == "sgd":
        return torch.optim.SGD(
            model_parameters,
            lr=learning_rate,
            momentum=0.0,
            weight_decay=weight_decay,
        )

    if normalized == "momentum":
        return torch.optim.SGD(
            model_parameters,
            lr=learning_rate,
            momentum=0.9,
            weight_decay=weight_decay,
        )

    if normalized == "nesterov":
        return torch.optim.SGD(
            model_parameters,
            lr=learning_rate,
            momentum=0.9,
            nesterov=True,
            weight_decay=weight_decay,
        )

    if normalized == "adagrad":
        return torch.optim.Adagrad(
            model_parameters,
            lr=learning_rate,
            weight_decay=weight_decay,
        )

    if normalized == "rmsprop":
        return torch.optim.RMSprop(
            model_parameters,
            lr=learning_rate,
            weight_decay=weight_decay,
        )

    if normalized == "adam":
        return torch.optim.Adam(
            model_parameters,
            lr=learning_rate,
            weight_decay=weight_decay,
        )

    if normalized == "adamw":
        return torch.optim.AdamW(
            model_parameters,
            lr=learning_rate,
            weight_decay=float(config.get("weight_decay", 0.01)),
        )

    raise ValueError(
        "Unknown optimizer "
        f"'{name}'. Supported optimizers: sgd, momentum, nesterov, adagrad, "
        "rmsprop, adam, adamw."
    )
