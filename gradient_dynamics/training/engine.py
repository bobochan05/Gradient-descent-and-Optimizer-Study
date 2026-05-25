from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from gradient_dynamics.data.dataset_info import get_dataset_info
from gradient_dynamics.data.loader import load_dataset
from gradient_dynamics.models.factory import build_model
from gradient_dynamics.optimizers.factory import build_optimizer
from gradient_dynamics.training.gradient_diagnostics import (
    compute_total_grad_norm,
    summarize_gradient_health,
)
from gradient_dynamics.training.logger import MetricLogger
from gradient_dynamics.training.schedulers import build_scheduler
from gradient_dynamics.training.trajectory import TrajectoryLogger
from gradient_dynamics.utils.config import save_config
from gradient_dynamics.utils.reproducibility import set_seed


def compute_grad_norm(model: nn.Module) -> float:
    return compute_total_grad_norm(model)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int = 0,
) -> tuple[float, float, dict[str, Any]]:
    model.train()
    running_loss = 0.0
    running_grad_norm = 0.0
    sample_count = 0
    batch_count = 0

    for inputs, targets in tqdm(loader, desc="train", leave=False):
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        grad_norm = compute_grad_norm(model)
        optimizer.step()

        batch_size = inputs.size(0)
        running_loss += loss.item() * batch_size
        running_grad_norm += grad_norm
        sample_count += batch_size
        batch_count += 1

    gradient_health = summarize_gradient_health(model, epoch)
    return running_loss / sample_count, running_grad_norm / max(batch_count, 1), gradient_health


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    sample_count = 0

    for inputs, targets in tqdm(loader, desc="validate", leave=False):
        inputs = inputs.to(device)
        targets = targets.to(device)

        logits = model(inputs)
        loss = criterion(logits, targets)
        predictions = logits.argmax(dim=1)

        batch_size = inputs.size(0)
        running_loss += loss.item() * batch_size
        correct += (predictions == targets).sum().item()
        sample_count += batch_size

    return running_loss / sample_count, correct / sample_count


def run_experiment(config: dict[str, Any]) -> dict[str, MetricLogger]:
    training_config = config["training"]
    model_config = config["model"]
    logging_config = config.get("logging", {})
    seed = int(training_config.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_dir = Path(logging_config.get("output_dir", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    dataset_metadata = get_dataset_info(str(config["dataset"].get("name", "mnist")))
    input_shape = tuple(dataset_metadata["input_shape"])

    set_seed(seed)
    initial_model = build_model(config, input_shape, int(dataset_metadata["num_classes"]))
    initial_state = deepcopy(initial_model.state_dict())
    criterion = nn.CrossEntropyLoss()
    epochs = int(training_config.get("epochs", 1))
    save_params_every = int(logging_config.get("save_params_every", 1))
    if save_params_every <= 0:
        raise ValueError("logging.save_params_every must be a positive integer.")
    loggers: dict[str, MetricLogger] = {}

    if logging_config.get("save_config", True):
        save_config(config, log_dir / "last_config.yaml")

    print(f"Device: {device}")
    print(f"Model parameters: {initial_model.get_num_parameters():,}")

    for optimizer_config in config["optimizers"]:
        optimizer_name = str(optimizer_config["name"]).lower()
        print(f"\nRunning optimizer: {optimizer_name}")

        set_seed(seed)
        train_loader, val_loader, dataset_metadata = load_dataset(config)
        model = build_model(
            config,
            tuple(dataset_metadata["input_shape"]),
            int(dataset_metadata["num_classes"]),
        ).to(device)
        model.load_state_dict(initial_state)

        optimizer_settings = {
            **training_config,
            **optimizer_config,
        }
        optimizer = build_optimizer(
            optimizer_name,
            model.parameters(),
            optimizer_settings,
        )
        scheduler = build_scheduler(optimizer, {"training": optimizer_settings})
        logger = MetricLogger(optimizer_name=optimizer_name, log_dir=log_dir)
        trajectory_logger = TrajectoryLogger(
            optimizer_name=optimizer_name,
            save_every=save_params_every,
        )
        trajectory_logger.log(model, epoch=0)

        for epoch in tqdm(range(1, epochs + 1), desc=f"{optimizer_name} epochs"):
            train_loss, grad_norm, gradient_health = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                criterion=criterion,
                device=device,
                epoch=epoch,
            )
            val_loss, accuracy = evaluate(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
            )
            per_layer_norms = gradient_health.get("per_layer", {})
            if not isinstance(per_layer_norms, dict):
                per_layer_norms = {}
            logger.log_train(epoch, train_loss, grad_norm, per_layer_norms)
            logger.log_val(epoch, val_loss, accuracy)
            logger.log_learning_rate(epoch, _current_learning_rate(optimizer))
            trajectory_logger.log(model, epoch)
            if scheduler is not None:
                scheduler.step()

            print(
                f"{optimizer_name} epoch {epoch:03d}: "
                f"train_loss={train_loss:.6f}, "
                f"val_loss={val_loss:.6f}, "
                f"accuracy={accuracy:.6f}, "
                f"grad_norm={grad_norm:.6f}"
            )

        trajectory_path = trajectory_logger.save(
            log_dir / "trajectories" / f"{optimizer_name}_trajectory.npz"
        )
        logger.log_trajectory_file(trajectory_path)
        logger.save(f"{optimizer_name}_metrics.json")
        logger.summary()
        loggers[optimizer_name] = logger

    _print_comparison_summary(loggers)
    return loggers


def _current_learning_rate(optimizer: torch.optim.Optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


def _print_comparison_summary(loggers: dict[str, MetricLogger]) -> None:
    print("\nOptimizer Comparison Summary")
    print("-" * 72)
    print(f"{'Optimizer':<16}{'Train Loss':>14}{'Val Loss':>14}{'Accuracy':>14}{'Grad Norm':>14}")

    for optimizer_name, logger in loggers.items():
        train_loss = MetricLogger._latest(logger.train_loss)
        val_loss = MetricLogger._latest(logger.val_loss)
        accuracy = MetricLogger._latest(logger.accuracy)
        grad_norm = MetricLogger._latest(logger.grad_norm)
        print(
            f"{optimizer_name:<16}"
            f"{train_loss:>14.6f}"
            f"{val_loss:>14.6f}"
            f"{accuracy:>14.6f}"
            f"{grad_norm:>14.6f}"
        )
