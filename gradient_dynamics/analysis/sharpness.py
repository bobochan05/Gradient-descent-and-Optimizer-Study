from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from gradient_dynamics.training.trajectory import flatten_parameters, unflatten_parameters


def estimate_sharpness(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    rho: float = 0.05,
    num_batches: int = 20,
) -> float:
    if rho <= 0:
        raise ValueError("rho must be positive.")
    if num_batches <= 0:
        raise ValueError("num_batches must be positive.")

    original_params = flatten_parameters(model)
    was_training = model.training

    try:
        model.to(device)
        model.eval()
        model.zero_grad(set_to_none=True)

        original_loss = _loss_with_gradients(model, loader, criterion, device, num_batches)
        grad_norm = _gradient_norm(model)
        if grad_norm == 0.0:
            return 0.0

        with torch.no_grad():
            scale = rho / grad_norm
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.add_(parameter.grad, alpha=scale)

        perturbed_loss = _evaluate_loss(model, loader, criterion, device, num_batches)
        return float(perturbed_loss - original_loss)
    finally:
        unflatten_parameters(original_params, model)
        model.zero_grad(set_to_none=True)
        model.train(was_training)


def compare_sharpness_across_optimizers(
    trajectories_dict: dict[str, np.ndarray],
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    config: dict[str, Any],
) -> dict[str, float]:
    sharpness_config = config.get("sharpness", {})
    rho = float(sharpness_config.get("rho", 0.05))
    num_batches = int(sharpness_config.get("num_batches", 20))
    original_params = flatten_parameters(model)
    sharpness: dict[str, float] = {}

    try:
        for optimizer_name, trajectory in trajectories_dict.items():
            matrix = np.asarray(trajectory)
            if matrix.ndim != 2 or matrix.shape[0] == 0:
                raise ValueError(f"Trajectory for {optimizer_name} must be non-empty and 2D.")
            unflatten_parameters(matrix[-1], model)
            sharpness[optimizer_name] = estimate_sharpness(
                model=model,
                loader=loader,
                criterion=criterion,
                device=device,
                rho=rho,
                num_batches=num_batches,
            )
    finally:
        unflatten_parameters(original_params, model)

    return sharpness


def print_sharpness_report(sharpness_dict: dict[str, float]) -> None:
    if not sharpness_dict:
        print("No sharpness values available.")
        return

    sharpest = max(sharpness_dict, key=sharpness_dict.get)
    flattest = min(sharpness_dict, key=sharpness_dict.get)

    print("\nSharpness Report")
    print("-" * 42)
    print(f"{'Optimizer':<18}{'Sharpness':>18}")
    for optimizer_name, sharpness in sharpness_dict.items():
        print(f"{optimizer_name:<18}{sharpness:>18.8f}")

    print(f"\nFlattest minimum: {flattest} ({sharpness_dict[flattest]:.8f})")
    print(f"Sharpest minimum: {sharpest} ({sharpness_dict[sharpest]:.8f})")


def _loss_with_gradients(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    num_batches: int,
) -> float:
    total_loss = 0.0
    sample_count = 0

    for batch_index, (inputs, targets) in enumerate(loader):
        if batch_index >= num_batches:
            break
        inputs = inputs.to(device)
        targets = targets.to(device)
        logits = model(inputs)
        loss = criterion(logits, targets)
        batch_size = inputs.size(0)
        total_loss += loss.item() * batch_size
        sample_count += batch_size
        loss.backward()

    if sample_count == 0:
        raise ValueError("Cannot estimate sharpness on an empty loader.")
    return float(total_loss / sample_count)


@torch.no_grad()
def _evaluate_loss(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    num_batches: int,
) -> float:
    total_loss = 0.0
    sample_count = 0

    for batch_index, (inputs, targets) in enumerate(loader):
        if batch_index >= num_batches:
            break
        inputs = inputs.to(device)
        targets = targets.to(device)
        logits = model(inputs)
        loss = criterion(logits, targets)
        batch_size = inputs.size(0)
        total_loss += loss.item() * batch_size
        sample_count += batch_size

    if sample_count == 0:
        raise ValueError("Cannot evaluate sharpness on an empty loader.")
    return float(total_loss / sample_count)


def _gradient_norm(model: nn.Module) -> float:
    total = 0.0
    for parameter in model.parameters():
        if parameter.grad is not None:
            norm = parameter.grad.detach().data.norm(2)
            total += norm.item() ** 2
    return total**0.5
