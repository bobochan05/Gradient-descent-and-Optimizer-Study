from __future__ import annotations

import math
from typing import Any

import torch


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
) -> torch.optim.lr_scheduler.LRScheduler | None:
    training_config = config.get("training", {})
    scheduler_name = training_config.get("scheduler")
    if scheduler_name is None:
        return None

    normalized = str(scheduler_name).lower()
    epochs = int(training_config.get("epochs", 1))

    if normalized == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(epochs, 1),
        )

    if normalized == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(training_config.get("scheduler_step_size", 10)),
            gamma=float(training_config.get("scheduler_gamma", 0.1)),
        )

    if normalized == "warmup_cosine":
        warmup_epochs = int(training_config.get("warmup_epochs", 5))

        def lr_lambda(epoch: int) -> float:
            if warmup_epochs > 0 and epoch < warmup_epochs:
                return float(epoch + 1) / float(warmup_epochs)
            cosine_epochs = max(epochs - warmup_epochs, 1)
            progress = min(max(epoch - warmup_epochs, 0), cosine_epochs) / cosine_epochs
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    raise ValueError(
        f"Unknown scheduler '{scheduler_name}'. Supported schedulers: cosine, step, warmup_cosine."
    )
