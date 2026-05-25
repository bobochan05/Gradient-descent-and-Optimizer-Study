from __future__ import annotations

import json
from pathlib import Path

from gradient_dynamics.utils.plotting import (
    plot_all,
    plot_pca_explained_variance,
    plot_pca_trajectories,
    plot_tortuosity_comparison,
    plot_trajectory_length_comparison,
)
from gradient_dynamics.analysis.pca import print_pca_summary, run_pca_pipeline
from gradient_dynamics.utils.trajectory_analysis import (
    compute_trajectory_stats,
    load_all_trajectories,
    print_trajectory_summary,
)


def load_logs(log_dir: str | Path = "logs") -> dict[str, dict[str, object]]:
    log_path = Path(log_dir)
    if not log_path.exists():
        raise FileNotFoundError(f"Log directory does not exist: {log_path}")

    logs: dict[str, dict[str, object]] = {}
    for json_path in sorted(log_path.glob("*_metrics.json")):
        with json_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        optimizer_name = str(payload.get("optimizer", json_path.stem.replace("_metrics", "")))
        logs[optimizer_name] = payload

    if not logs:
        raise FileNotFoundError(f"No optimizer metric logs found in {log_path}")

    return logs


def main() -> None:
    log_dir = Path("logs")
    figure_dir = log_dir / "figures"
    logs = load_logs(log_dir)
    plot_all(logs, figure_dir)

    try:
        trajectories = load_all_trajectories(log_dir)
    except FileNotFoundError as exc:
        print(f"Skipping trajectory analysis: {exc}")
        return

    stats = compute_trajectory_stats(trajectories)
    print_trajectory_summary(stats)
    length_path = figure_dir / "trajectory_path_length.png"
    tortuosity_path = figure_dir / "trajectory_tortuosity.png"
    plot_trajectory_length_comparison(stats, length_path)
    plot_tortuosity_comparison(stats, tortuosity_path)
    print(f"Saved figure: {length_path}")
    print(f"Saved figure: {tortuosity_path}")

    try:
        _, projected, metadata = run_pca_pipeline(log_dir=log_dir, output_dir=log_dir / "pca")
    except Exception as exc:
        print(f"Skipping PCA projection: {exc}")
        return

    print_pca_summary(metadata)
    pca_path = figure_dir / "pca_optimizer_trajectories.png"
    variance_path = figure_dir / "pca_explained_variance.png"
    plot_pca_trajectories(projected, pca_path)
    plot_pca_explained_variance(metadata, variance_path)
    print(f"Saved PCA artifacts to: {log_dir / 'pca'}")
    print(f"Saved figure: {pca_path}")
    print(f"Saved figure: {variance_path}")


if __name__ == "__main__":
    main()
