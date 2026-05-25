from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA

from gradient_dynamics.utils.trajectory_analysis import load_all_trajectories


def fit_pca_on_trajectories(
    trajectories: dict[str, np.ndarray],
    n_components: int = 2,
) -> tuple[PCA, dict[str, np.ndarray]]:
    if n_components < 2:
        raise ValueError("n_components must be at least 2 for trajectory visualization.")
    if not trajectories:
        raise ValueError("No trajectories were provided.")

    parameter_counts = {name: np.asarray(values).shape[1] for name, values in trajectories.items()}
    if len(set(parameter_counts.values())) != 1:
        raise ValueError(
            "All trajectories must have the same parameter dimension. "
            f"Observed dimensions: {parameter_counts}"
        )

    stacked = np.vstack([np.asarray(values) for values in trajectories.values()])
    if stacked.ndim != 2 or stacked.shape[0] < n_components:
        raise ValueError(
            "Need at least two trajectory snapshots across all optimizers to fit PCA."
        )

    pca = PCA(n_components=n_components)
    pca.fit(stacked)
    projected = {
        optimizer_name: pca.transform(np.asarray(trajectory))
        for optimizer_name, trajectory in trajectories.items()
    }
    return pca, projected


def run_pca_pipeline(
    log_dir: str | Path = "logs",
    output_dir: str | Path | None = None,
    n_components: int = 2,
) -> tuple[PCA, dict[str, np.ndarray], dict[str, Any]]:
    log_path = Path(log_dir)
    output_path = Path(output_dir) if output_dir is not None else log_path / "pca"
    output_path.mkdir(parents=True, exist_ok=True)

    trajectories = load_all_trajectories(log_path)
    pca, projected = fit_pca_on_trajectories(trajectories, n_components=n_components)
    metadata = save_pca_results(pca, projected, trajectories, output_path)
    return pca, projected, metadata


def save_pca_results(
    pca: PCA,
    projected: dict[str, np.ndarray],
    trajectories: dict[str, np.ndarray],
    output_dir: str | Path,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    model_path = output_path / "pca_model.pkl"
    with model_path.open("wb") as file:
        pickle.dump(pca, file)

    arrays_path = output_path / "pca_model.npz"
    np.savez(
        arrays_path,
        components=pca.components_,
        mean=pca.mean_,
        explained_variance=pca.explained_variance_,
        explained_variance_ratio=pca.explained_variance_ratio_,
        singular_values=pca.singular_values_,
    )

    projected_path = output_path / "projected_trajectories.npz"
    np.savez(projected_path, **projected)

    for optimizer_name, points in projected.items():
        np.savez(
            output_path / f"{optimizer_name}_projected.npz",
            optimizer_name=np.array(optimizer_name),
            projected=points,
        )

    trajectory_lengths = {
        optimizer_name: int(np.asarray(trajectory).shape[0])
        for optimizer_name, trajectory in trajectories.items()
    }
    metadata: dict[str, Any] = {
        "n_components": int(pca.n_components_),
        "num_optimizers": len(projected),
        "num_total_snapshots": int(sum(trajectory_lengths.values())),
        "num_parameters": int(pca.components_.shape[1]),
        "optimizers": sorted(projected),
        "trajectory_lengths": trajectory_lengths,
        "explained_variance": [float(value) for value in pca.explained_variance_],
        "explained_variance_ratio": [
            float(value) for value in pca.explained_variance_ratio_
        ],
        "cumulative_explained_variance_ratio": [
            float(value) for value in np.cumsum(pca.explained_variance_ratio_)
        ],
        "model_path": str(model_path),
        "arrays_path": str(arrays_path),
        "projected_path": str(projected_path),
    }

    metadata_path = output_path / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    return metadata


def load_projected_trajectories(pca_dir: str | Path = "logs/pca") -> dict[str, np.ndarray]:
    pca_path = Path(pca_dir)
    combined_path = pca_path / "projected_trajectories.npz"
    if not combined_path.exists():
        raise FileNotFoundError(f"No projected trajectories found at {combined_path}")

    with np.load(combined_path, allow_pickle=False) as payload:
        return {key: np.asarray(payload[key]) for key in payload.files}


def print_pca_summary(metadata: dict[str, Any]) -> None:
    ratios = metadata.get("explained_variance_ratio", [])
    cumulative = metadata.get("cumulative_explained_variance_ratio", [])
    pc1 = float(ratios[0]) if len(ratios) >= 1 else float("nan")
    pc2 = float(ratios[1]) if len(ratios) >= 2 else float("nan")
    total = float(cumulative[1]) if len(cumulative) >= 2 else float("nan")

    print("\nPCA Trajectory Projection")
    print("-" * 68)
    print(f"Optimizers: {', '.join(metadata.get('optimizers', []))}")
    print(f"Total snapshots: {metadata.get('num_total_snapshots')}")
    print(f"Parameter dimension: {metadata.get('num_parameters')}")
    print(f"PC1 explained variance: {pc1:.4f}")
    print(f"PC2 explained variance: {pc2:.4f}")
    print(f"PC1 + PC2 explained variance: {total:.4f}")
