from __future__ import annotations

from typing import Any

from torch import nn


def compute_total_grad_norm(model: nn.Module) -> float:
    total_norm_squared = 0.0
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter_norm = parameter.grad.detach().data.norm(2)
            total_norm_squared += parameter_norm.item() ** 2
    return total_norm_squared**0.5


def compute_per_layer_grad_norms(model: nn.Module) -> dict[str, float]:
    per_layer: dict[str, float] = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            per_layer[name] = float(parameter.grad.detach().data.norm(2).item())
    return per_layer


def detect_vanishing_gradients(grad_norm: float, threshold: float = 1e-4) -> bool:
    return grad_norm < threshold


def detect_exploding_gradients(grad_norm: float, threshold: float = 100.0) -> bool:
    return grad_norm > threshold


def summarize_gradient_health(model: nn.Module, epoch: int) -> dict[str, Any]:
    total_norm = compute_total_grad_norm(model)
    per_layer = compute_per_layer_grad_norms(model)
    vanishing = detect_vanishing_gradients(total_norm)
    exploding = detect_exploding_gradients(total_norm)

    status = "healthy"
    if vanishing:
        status = "vanishing"
    elif exploding:
        status = "exploding"

    print(
        f"Gradient health epoch {epoch:03d}: "
        f"total_norm={total_norm:.6e}, "
        f"layers={len(per_layer)}, "
        f"status={status}"
    )

    return {
        "epoch": epoch,
        "total_norm": total_norm,
        "per_layer": per_layer,
        "vanishing": vanishing,
        "exploding": exploding,
    }
