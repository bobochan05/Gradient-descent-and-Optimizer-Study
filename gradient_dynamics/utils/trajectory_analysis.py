from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def load_all_trajectories(log_dir: str | Path) -> dict[str, np.ndarray]:
    trajectory_dir = Path(log_dir) / "trajectories"
    if not trajectory_dir.exists():
        raise FileNotFoundError(f"Trajectory directory does not exist: {trajectory_dir}")

    trajectories: dict[str, np.ndarray] = {}
    for path in sorted(trajectory_dir.glob("*_trajectory.npz")):
        optimizer_name = path.stem.replace("_trajectory", "")
        with np.load(path, allow_pickle=False) as payload:
            trajectories[optimizer_name] = np.asarray(payload["trajectory"])

    if not trajectories:
        raise FileNotFoundError(f"No trajectory files found in {trajectory_dir}")

    return trajectories


def compute_trajectory_stats(trajectories_dict: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for optimizer_name, trajectory in trajectories_dict.items():
        matrix = np.asarray(trajectory)
        if matrix.ndim != 2:
            raise ValueError(f"Trajectory for {optimizer_name} must be a 2D array.")

        if matrix.shape[0] < 2:
            path_length = 0.0
            displacement = 0.0
        else:
            steps = np.diff(matrix, axis=0)
            step_lengths = np.linalg.norm(steps, axis=1)
            path_length = float(np.sum(step_lengths))
            displacement = float(np.linalg.norm(matrix[-1] - matrix[0]))

        if displacement == 0.0:
            tortuosity = float("inf") if path_length > 0 else 0.0
        else:
            tortuosity = float(path_length / displacement)

        stats[optimizer_name] = {
            "path_length": path_length,
            "displacement": displacement,
            "tortuosity": tortuosity,
        }

    return stats


def print_trajectory_summary(stats_dict: dict[str, dict[str, Any]]) -> None:
    print("\nTrajectory Summary")
    print("-" * 68)
    print(
        f"{'Optimizer':<16}"
        f"{'Path Length':>16}"
        f"{'Displacement':>16}"
        f"{'Tortuosity':>16}"
    )
    for optimizer_name, stats in stats_dict.items():
        print(
            f"{optimizer_name:<16}"
            f"{float(stats['path_length']):>16.6f}"
            f"{float(stats['displacement']):>16.6f}"
            f"{float(stats['tortuosity']):>16.6f}"
        )
