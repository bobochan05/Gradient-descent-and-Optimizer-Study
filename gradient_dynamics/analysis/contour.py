from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm

from gradient_dynamics.data.dataset_info import get_dataset_info
from gradient_dynamics.data.loader import load_dataset
from gradient_dynamics.models.factory import build_model
from gradient_dynamics.training.trajectory import unflatten_parameters
from gradient_dynamics.utils.trajectory_analysis import load_all_trajectories


def reconstruct_params(
    center: np.ndarray,
    direction1: np.ndarray,
    direction2: np.ndarray,
    alpha: float,
    beta: float,
) -> np.ndarray:
    return center + alpha * direction1 + beta * direction2


def evaluate_loss_at_params(
    flat_params: np.ndarray,
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int = 50,
) -> float:
    original_params = np.concatenate(
        [
            parameter.detach().cpu().numpy().reshape(-1).copy()
            for parameter in model.parameters()
        ],
        axis=0,
    )

    try:
        unflatten_parameters(flat_params, model)
        model.to(device)
        model.eval()
        total_loss = 0.0
        sample_count = 0

        with torch.no_grad():
            for batch_index, (inputs, targets) in enumerate(loader):
                if batch_index >= max_batches:
                    break
                inputs = inputs.to(device)
                targets = targets.to(device)
                logits = model(inputs)
                loss = criterion(logits, targets)
                batch_size = inputs.size(0)
                total_loss += loss.item() * batch_size
                sample_count += batch_size

        if sample_count == 0:
            raise ValueError("Cannot evaluate loss on an empty data loader.")
        return float(total_loss / sample_count)
    finally:
        unflatten_parameters(original_params, model)


def build_loss_grid(
    center: np.ndarray,
    pca,
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    grid_range: float = 1.0,
    grid_resolution: int = 30,
    max_batches: int = 50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if grid_resolution <= 1:
        raise ValueError("grid_resolution must be greater than 1.")
    if grid_range <= 0:
        raise ValueError("grid_range must be positive.")

    components = _pca_components(pca)
    direction1 = components[0]
    direction2 = components[1]
    alphas = np.linspace(-grid_range, grid_range, grid_resolution)
    betas = np.linspace(-grid_range, grid_range, grid_resolution)
    loss_grid = np.zeros((grid_resolution, grid_resolution), dtype=np.float64)

    progress = tqdm(
        total=grid_resolution * grid_resolution,
        desc="Reconstructing loss grid",
    )
    for beta_index, beta in enumerate(betas):
        for alpha_index, alpha in enumerate(alphas):
            flat_params = reconstruct_params(center, direction1, direction2, alpha, beta)
            loss_grid[beta_index, alpha_index] = evaluate_loss_at_params(
                flat_params=flat_params,
                model=model,
                loader=loader,
                criterion=criterion,
                device=device,
                max_batches=max_batches,
            )
            progress.update(1)
    progress.close()

    return alphas, betas, loss_grid


def run_contour_pipeline(
    config: dict[str, Any],
    log_dir: str | Path,
    output_dir: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Reconstruct a 2D PCA slice of the neural-network loss landscape.

    The method uses the final parameter vector from the best optimizer run as
    the center point, then spans a 2D plane using the first two PCA directions
    learned from optimizer trajectories. Each point on that plane is converted
    back into a full model parameter vector, loaded into a fresh model, and
    evaluated on a deterministic validation loader. The resulting loss grid is
    a projected slice of the true high-dimensional surface, suitable for
    overlaying PCA-projected optimizer trajectories.
    """
    log_path = Path(log_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    pca = _load_pca(log_path / "pca")
    trajectories = load_all_trajectories(log_path)
    best_optimizer = _select_best_optimizer(log_path, trajectories)
    center = trajectories[best_optimizer][-1]
    projected_dict = _project_trajectories_on_centered_plane(pca, trajectories, center)

    dataset_info = get_dataset_info(str(config["dataset"].get("name", "mnist")))
    _, val_loader, metadata = load_dataset(config)
    model = build_model(
        config,
        tuple(metadata.get("input_shape", dataset_info["input_shape"])),
        int(metadata.get("num_classes", dataset_info["num_classes"])),
    )
    device = _resolve_device(config)
    model.to(device)
    criterion = nn.CrossEntropyLoss()

    contour_config = config.get("contour", {})
    grid_range = float(contour_config.get("grid_range", 1.0))
    grid_resolution = int(contour_config.get("grid_resolution", 30))
    max_batches = int(contour_config.get("max_batches", 50))

    alphas, betas, loss_grid = build_loss_grid(
        center=center,
        pca=pca,
        model=model,
        loader=val_loader,
        criterion=criterion,
        device=device,
        grid_range=grid_range,
        grid_resolution=grid_resolution,
        max_batches=max_batches,
    )

    grid_path = output_path / "loss_grid.npz"
    np.savez(
        grid_path,
        alphas=alphas,
        betas=betas,
        loss_grid=loss_grid,
        best_optimizer=np.array(best_optimizer),
        center=center,
    )
    projected_path = output_path / "projected_trajectories_centered.npz"
    np.savez(projected_path, **projected_dict)
    metadata_path = output_path / "contour_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "best_optimizer": best_optimizer,
                "grid_range": grid_range,
                "grid_resolution": grid_resolution,
                "max_batches": max_batches,
                "grid_path": str(grid_path),
                "projected_path": str(projected_path),
            },
            file,
            indent=2,
        )

    return alphas, betas, loss_grid, projected_dict


def _resolve_device(config: dict[str, Any]) -> torch.device:
    requested = str(config.get("training", {}).get("device", "auto"))
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _pca_components(pca) -> np.ndarray:
    if hasattr(pca, "components_"):
        components = np.asarray(pca.components_)
    elif isinstance(pca, dict) and "components" in pca:
        components = np.asarray(pca["components"])
    elif isinstance(pca, np.lib.npyio.NpzFile) and "components" in pca.files:
        components = np.asarray(pca["components"])
    else:
        raise ValueError("PCA object must expose components_ or a 'components' array.")

    if components.shape[0] < 2:
        raise ValueError("PCA must contain at least two components.")
    return components


def _load_pca(pca_dir: Path):
    if not pca_dir.exists():
        raise FileNotFoundError(f"PCA directory does not exist: {pca_dir}")

    for name in ("pca_model.pkl", "pca.pkl", "fitted_pca.pkl", "pca_model.joblib", "pca.joblib"):
        path = pca_dir / name
        if path.exists():
            if path.suffix == ".joblib":
                import joblib

                return joblib.load(path)
            with path.open("rb") as file:
                return pickle.load(file)

    for name in ("pca_model.npz", "pca.npz", "fitted_pca.npz"):
        path = pca_dir / name
        if path.exists():
            payload = np.load(path, allow_pickle=False)
            if "components" not in payload.files and "components_" not in payload.files:
                raise ValueError(f"PCA archive lacks components array: {path}")
            key = "components" if "components" in payload.files else "components_"
            return {"components": np.asarray(payload[key])}

    raise FileNotFoundError(
        f"No PCA model found in {pca_dir}. Expected pkl, joblib, or npz PCA artifact."
    )


def _load_projected_trajectories(pca_dir: Path) -> dict[str, np.ndarray]:
    projected: dict[str, np.ndarray] = {}
    if not pca_dir.exists():
        return projected

    combined_path = pca_dir / "projected_trajectories.npz"
    if combined_path.exists():
        with np.load(combined_path, allow_pickle=False) as payload:
            for key in payload.files:
                projected[key.replace("_projected", "")] = np.asarray(payload[key])
        return projected

    for path in sorted(pca_dir.glob("*_projected.npz")):
        optimizer = path.stem.replace("_projected", "")
        with np.load(path, allow_pickle=False) as payload:
            key = "projected" if "projected" in payload.files else payload.files[0]
            projected[optimizer] = np.asarray(payload[key])

    for path in sorted(pca_dir.glob("*_projected.npy")):
        optimizer = path.stem.replace("_projected", "")
        projected[optimizer] = np.load(path, allow_pickle=False)

    return projected


def _project_trajectories_on_centered_plane(
    pca,
    trajectories: dict[str, np.ndarray],
    center: np.ndarray,
) -> dict[str, np.ndarray]:
    components = _pca_components(pca)
    return {
        optimizer: (trajectory - center) @ components[:2].T
        for optimizer, trajectory in trajectories.items()
    }


def _select_best_optimizer(log_path: Path, trajectories: dict[str, np.ndarray]) -> str:
    report_path = log_path / "benchmark_report.json"
    if report_path.exists():
        with report_path.open("r", encoding="utf-8") as file:
            report = json.load(file)
        summary = report.get("summary", [])
        if summary:
            best = max(summary, key=lambda row: float(row.get("best_accuracy", float("-inf"))))
            optimizer = str(best["optimizer"])
            if optimizer in trajectories:
                return optimizer

    if "adam" in trajectories:
        return "adam"
    return sorted(trajectories)[0]
