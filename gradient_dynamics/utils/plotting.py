from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_loss_curves(logs_dict: dict[str, Any], save_path: str | Path):
    logs = _normalize_logs(logs_dict)
    fig, ax = plt.subplots(figsize=(9, 6))

    for optimizer_name, log in logs.items():
        train_epochs, train_values = _series(log.get("train_loss", []))
        val_epochs, val_values = _series(log.get("val_loss", []))
        (line,) = ax.plot(train_epochs, train_values, linewidth=2.2, label=f"{optimizer_name} train")
        ax.plot(
            val_epochs,
            val_values,
            linestyle="--",
            linewidth=2.2,
            color=line.get_color(),
            label=f"{optimizer_name} val",
        )

    ax.set_title("Loss Curves", fontsize=16, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=13)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10, frameon=True)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_accuracy_curves(logs_dict: dict[str, Any], save_path: str | Path):
    logs = _normalize_logs(logs_dict)
    fig, ax = plt.subplots(figsize=(9, 6))

    for optimizer_name, log in logs.items():
        epochs, values = _series(log.get("accuracy", []))
        ax.plot(epochs, values, marker="o", linewidth=2.2, label=optimizer_name)

    ax.set_title("Validation Accuracy", fontsize=16, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("Accuracy", fontsize=13)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10, frameon=True)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_grad_norm_curves(logs_dict: dict[str, Any], save_path: str | Path):
    logs = _normalize_logs(logs_dict)
    fig, ax = plt.subplots(figsize=(9, 6))

    for optimizer_name, log in logs.items():
        epochs, values = _series(log.get("grad_norm", []))
        ax.plot(epochs, values, marker="o", linewidth=2.2, label=optimizer_name)

    ax.set_yscale("log")
    ax.set_title("Gradient Norm During Training", fontsize=16, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("Total Gradient L2 Norm", fontsize=13)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=10, frameon=True)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_per_layer_grad_norms(
    per_layer_dict: dict[str, float],
    epoch: int,
    optimizer_name: str,
    save_path: str | Path,
):
    sorted_items = sorted(per_layer_dict.items(), key=lambda item: _layer_sort_key(item[0]))
    layer_names = [name for name, _ in sorted_items]
    values = [float(value) for _, value in sorted_items]

    height = max(5.0, 0.42 * max(len(layer_names), 1))
    fig, ax = plt.subplots(figsize=(10, height))
    ax.barh(layer_names, values)
    ax.invert_yaxis()
    ax.set_title(
        f"Per-Layer Gradient Norms \u2014 {optimizer_name} \u2014 Epoch {epoch}",
        fontsize=16,
        fontweight="bold",
    )
    ax.set_xlabel("Gradient L2 Norm", fontsize=13)
    ax.set_ylabel("Layer Parameter", fontsize=13)
    ax.tick_params(axis="both", labelsize=10)
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_optimizer_comparison_bar(report_df: Any, metric: str, save_path: str | Path):
    rows = _coerce_report_rows(report_df)
    if not rows:
        raise ValueError("Cannot plot optimizer comparison from an empty report.")
    if metric not in rows[0]:
        available = ", ".join(rows[0].keys())
        raise ValueError(f"Metric '{metric}' not found. Available columns: {available}")

    optimizer_names = [str(row["optimizer"]) for row in rows]
    values = [float(row[metric]) for row in rows]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(optimizer_names, values)
    ax.set_title(f"Optimizer Comparison: {metric}", fontsize=16, fontweight="bold")
    ax.set_xlabel("Optimizer", fontsize=13)
    ax.set_ylabel(metric, fontsize=13)
    ax.tick_params(axis="x", labelrotation=30, labelsize=11)
    ax.tick_params(axis="y", labelsize=11)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_all(logs_dict: dict[str, Any], output_dir: str | Path) -> list[Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    saved_paths = [
        output_path / "loss_curves.png",
        output_path / "accuracy_curves.png",
        output_path / "grad_norm_curves.png",
        output_path / "gradient_noise.png",
    ]

    plot_loss_curves(logs_dict, saved_paths[0])
    plot_accuracy_curves(logs_dict, saved_paths[1])
    plot_grad_norm_curves(logs_dict, saved_paths[2])
    plot_gradient_noise(logs_dict, saved_paths[3])

    logs = _normalize_logs(logs_dict)
    for optimizer_name, log in logs.items():
        per_layer_entries = log.get("per_layer_grad_norms", [])
        if not per_layer_entries:
            continue
        latest = per_layer_entries[-1]
        epoch = int(latest.get("epoch", len(per_layer_entries)))
        per_layer = latest.get("value", latest.get("per_layer", {}))
        if isinstance(per_layer, dict) and per_layer:
            layer_path = output_path / f"{optimizer_name}_per_layer_grad_norms_epoch_{epoch}.png"
            plot_per_layer_grad_norms(per_layer, epoch, optimizer_name, layer_path)
            saved_paths.append(layer_path)

    for path in saved_paths:
        print(f"Saved figure: {path}")

    return saved_paths


def plot_benchmark_report(report_df: Any, output_dir: str | Path) -> list[Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    metrics = [
        "final_train_loss",
        "final_val_loss",
        "best_accuracy",
        "mean_grad_norm",
        "max_grad_norm",
    ]
    saved_paths: list[Path] = []
    for metric in metrics:
        save_path = output_path / f"optimizer_comparison_{metric}.png"
        plot_optimizer_comparison_bar(report_df, metric, save_path)
        saved_paths.append(save_path)
        print(f"Saved figure: {save_path}")
    return saved_paths


def plot_architecture_comparison(
    results_by_arch: dict[str, Any],
    metric: str,
    save_path: str | Path,
):
    if not results_by_arch:
        raise ValueError("results_by_arch must not be empty.")

    arch_metric_values: dict[str, dict[str, float]] = {}
    optimizer_names: list[str] = []

    for arch_name, logs_dict in results_by_arch.items():
        logs = _normalize_logs(logs_dict)
        arch_metric_values[arch_name] = {}
        for optimizer_name, log in logs.items():
            value = _extract_metric(log, metric)
            arch_metric_values[arch_name][optimizer_name] = value
            if optimizer_name not in optimizer_names:
                optimizer_names.append(optimizer_name)

    architecture_names = list(arch_metric_values.keys())
    x_positions = list(range(len(optimizer_names)))
    group_width = 0.8
    bar_width = group_width / max(len(architecture_names), 1)

    fig, ax = plt.subplots(figsize=(10, 6))
    for arch_index, arch_name in enumerate(architecture_names):
        offset = (arch_index - (len(architecture_names) - 1) / 2) * bar_width
        values = [
            arch_metric_values[arch_name].get(optimizer_name, float("nan"))
            for optimizer_name in optimizer_names
        ]
        positions = [position + offset for position in x_positions]
        ax.bar(positions, values, width=bar_width, label=arch_name)

    ax.set_title(f"Architecture Comparison: {metric}", fontsize=16, fontweight="bold")
    ax.set_xlabel("Optimizer", fontsize=13)
    ax.set_ylabel(metric, fontsize=13)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(optimizer_names, rotation=30, ha="right")
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=10, frameon=True)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_parameter_count_vs_accuracy(arch_summary: Any, save_path: str | Path):
    rows = _coerce_report_rows(arch_summary)
    if not rows:
        raise ValueError("arch_summary must not be empty.")

    fig, ax = plt.subplots(figsize=(9, 6))
    for row in rows:
        num_parameters = float(row["num_parameters"])
        best_accuracy = float(row["best_accuracy"])
        label = str(row.get("label", f"{row.get('architecture', 'arch')}:{row.get('optimizer', 'opt')}"))
        ax.scatter(num_parameters, best_accuracy, s=80)
        ax.annotate(label, (num_parameters, best_accuracy), textcoords="offset points", xytext=(6, 5))

    ax.set_title("Parameter Count vs Best Accuracy", fontsize=16, fontweight="bold")
    ax.set_xlabel("Trainable Parameters", fontsize=13)
    ax.set_ylabel("Best Validation Accuracy", fontsize=13)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_dataset_comparison(
    results_by_dataset: dict[str, Any],
    optimizer: str,
    metric: str,
    save_path: str | Path,
):
    if not results_by_dataset:
        raise ValueError("results_by_dataset must not be empty.")

    fig, ax = plt.subplots(figsize=(9, 6))
    for dataset_name, logs_dict in results_by_dataset.items():
        logs = _normalize_logs(logs_dict)
        if optimizer not in logs:
            available = ", ".join(sorted(logs))
            raise ValueError(
                f"Optimizer '{optimizer}' not found for dataset '{dataset_name}'. "
                f"Available optimizers: {available}."
            )
        epochs, values = _metric_series(logs[optimizer], metric)
        ax.plot(epochs, values, marker="o", linewidth=2.2, label=dataset_name)

    ax.set_title(f"Dataset Comparison: {optimizer} {metric}", fontsize=16, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel(metric, fontsize=13)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10, frameon=True)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_gradient_noise(logs_dict: dict[str, Any], save_path: str | Path):
    logs = _normalize_logs(logs_dict)
    optimizer_names: list[str] = []
    coefficients: list[float] = []

    for optimizer_name, log in logs.items():
        _, grad_values = _series(log.get("grad_norm", []))
        if not grad_values:
            coefficient = float("nan")
        else:
            mean_value = sum(grad_values) / len(grad_values)
            variance = sum((value - mean_value) ** 2 for value in grad_values) / len(grad_values)
            std_value = variance**0.5
            coefficient = std_value / mean_value if mean_value != 0 else float("inf")
        optimizer_names.append(optimizer_name)
        coefficients.append(coefficient)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(optimizer_names, coefficients)
    ax.set_title("Gradient Noise by Optimizer", fontsize=16, fontweight="bold")
    ax.set_xlabel("Optimizer", fontsize=13)
    ax.set_ylabel("Coefficient of Variation of Gradient Norm", fontsize=13)
    ax.tick_params(axis="x", labelrotation=30, labelsize=11)
    ax.tick_params(axis="y", labelsize=11)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_trajectory_length_comparison(stats_dict: dict[str, dict[str, float]], save_path: str | Path):
    optimizer_names = list(stats_dict.keys())
    values = [float(stats_dict[name]["path_length"]) for name in optimizer_names]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(optimizer_names, values)
    ax.set_title("Parameter-Space Path Length", fontsize=16, fontweight="bold")
    ax.set_xlabel("Optimizer", fontsize=13)
    ax.set_ylabel("Path Length", fontsize=13)
    ax.tick_params(axis="x", labelrotation=30, labelsize=11)
    ax.tick_params(axis="y", labelsize=11)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_tortuosity_comparison(stats_dict: dict[str, dict[str, float]], save_path: str | Path):
    optimizer_names = list(stats_dict.keys())
    values = [float(stats_dict[name]["tortuosity"]) for name in optimizer_names]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(optimizer_names, values)
    ax.set_title("Parameter-Space Trajectory Tortuosity", fontsize=16, fontweight="bold")
    ax.set_xlabel("Optimizer", fontsize=13)
    ax.set_ylabel("Tortuosity", fontsize=13)
    ax.tick_params(axis="x", labelrotation=30, labelsize=11)
    ax.tick_params(axis="y", labelsize=11)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_pca_trajectories(projected_dict: dict[str, Any], save_path: str | Path):
    if not projected_dict:
        raise ValueError("projected_dict must not be empty.")

    fig, ax = plt.subplots(figsize=(9, 7))
    for optimizer_name, trajectory in projected_dict.items():
        projected = np.asarray(trajectory)
        if projected.ndim != 2 or projected.shape[1] < 2 or projected.shape[0] == 0:
            continue
        (line,) = ax.plot(
            projected[:, 0],
            projected[:, 1],
            marker="o",
            linewidth=2.2,
            markersize=4,
            label=optimizer_name,
        )
        ax.scatter(
            projected[0, 0],
            projected[0, 1],
            marker="o",
            s=70,
            color=line.get_color(),
            edgecolor="black",
            linewidth=0.7,
            zorder=4,
        )
        ax.scatter(
            projected[-1, 0],
            projected[-1, 1],
            marker="*",
            s=150,
            color=line.get_color(),
            edgecolor="black",
            linewidth=0.7,
            zorder=5,
        )

    ax.set_title("PCA Projection of Optimizer Trajectories", fontsize=16, fontweight="bold")
    ax.set_xlabel("PC1", fontsize=13)
    ax.set_ylabel("PC2", fontsize=13)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10, frameon=True)
    fig.text(
        0.5,
        0.015,
        "Start = circle, end = star. PCA axes are trajectory-variance directions.",
        ha="center",
        fontsize=10,
        color="dimgray",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    _save_figure(fig, save_path, dpi=200)
    return fig


def plot_pca_explained_variance(metadata: dict[str, Any], save_path: str | Path):
    ratios = metadata.get("explained_variance_ratio", [])
    if not ratios:
        raise ValueError("metadata must include explained_variance_ratio.")

    component_ids = list(range(1, len(ratios) + 1))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(component_ids, [float(value) for value in ratios])
    ax.set_title("PCA Explained Variance", fontsize=16, fontweight="bold")
    ax.set_xlabel("Principal Component", fontsize=13)
    ax.set_ylabel("Explained Variance Ratio", fontsize=13)
    ax.set_xticks(component_ids)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    _save_figure(fig, save_path, dpi=200)
    return fig


def plot_loss_contour(
    alphas,
    betas,
    loss_grid,
    projected_dict: dict[str, Any],
    save_path: str | Path,
    log_scale: bool = False,
    levels: int = 30,
):
    alphas = np.asarray(alphas)
    betas = np.asarray(betas)
    losses = np.asarray(loss_grid)
    values = np.log1p(losses) if log_scale else losses

    fig, ax = plt.subplots(figsize=(11, 8))
    contour = ax.contourf(alphas, betas, values, levels=levels, cmap="viridis")
    line_contours = ax.contour(
        alphas,
        betas,
        values,
        levels=max(8, min(levels // 2, 20)),
        colors="white",
        alpha=0.25,
        linewidths=0.7,
    )
    ax.clabel(line_contours, inline=True, fontsize=8, fmt="%.2f")

    colorbar = fig.colorbar(contour, ax=ax, pad=0.02)
    colorbar.set_label("Loss", fontsize=12)

    for optimizer_name, trajectory in projected_dict.items():
        projected = np.asarray(trajectory)
        if projected.ndim != 2 or projected.shape[1] < 2 or projected.shape[0] == 0:
            continue
        (line,) = ax.plot(
            projected[:, 0],
            projected[:, 1],
            linewidth=2.2,
            marker=None,
            label=optimizer_name,
        )
        ax.scatter(
            projected[0, 0],
            projected[0, 1],
            marker="o",
            s=55,
            color=line.get_color(),
            edgecolor="black",
            linewidth=0.6,
            zorder=4,
        )
        ax.scatter(
            projected[-1, 0],
            projected[-1, 1],
            marker="*",
            s=130,
            color=line.get_color(),
            edgecolor="black",
            linewidth=0.6,
            zorder=5,
        )

    ax.set_title(
        "Loss Landscape (PCA Projection) with Optimizer Trajectories",
        fontsize=16,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("PC1 direction", fontsize=13)
    ax.set_ylabel("PC2 direction", fontsize=13)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, alpha=0.18)
    ax.legend(fontsize=10, frameon=True, loc="best")
    fig.text(
        0.5,
        0.015,
        "2D projection - not the true high-dimensional surface",
        ha="center",
        fontsize=10,
        color="dimgray",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    _save_figure(fig, save_path, dpi=200)
    return fig


def plot_loss_contour_3d(alphas, betas, loss_grid, save_path: str | Path):
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    alphas = np.asarray(alphas)
    betas = np.asarray(betas)
    losses = np.asarray(loss_grid)
    alpha_grid, beta_grid = np.meshgrid(alphas, betas)

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")
    surface = ax.plot_surface(
        alpha_grid,
        beta_grid,
        losses,
        cmap="viridis",
        linewidth=0,
        antialiased=True,
        alpha=0.95,
    )
    fig.colorbar(surface, ax=ax, shrink=0.68, pad=0.08, label="Loss")
    ax.set_title("3D Loss Surface (PCA Projection)", fontsize=16, fontweight="bold", pad=18)
    ax.set_xlabel("PC1 direction", fontsize=12, labelpad=10)
    ax.set_ylabel("PC2 direction", fontsize=12, labelpad=10)
    ax.set_zlabel("Loss", fontsize=12, labelpad=10)
    ax.view_init(elev=32, azim=-135)
    fig.tight_layout()
    _save_figure(fig, save_path, dpi=200)
    return fig


def plot_learning_rate_schedule(logs_dict: dict[str, Any], save_path: str | Path):
    logs = _normalize_logs(logs_dict)
    fig, ax = plt.subplots(figsize=(9, 6))

    for optimizer_name, log in logs.items():
        entries = log.get("learning_rate", [])
        if not entries:
            continue
        epochs, values = _series(entries)
        ax.plot(epochs, values, marker="o", linewidth=2.2, label=optimizer_name)

    ax.set_title("Learning Rate Schedule", fontsize=16, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("Learning Rate", fontsize=13)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10, frameon=True)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_sharpness_comparison(sharpness_dict: dict[str, float], save_path: str | Path):
    if not sharpness_dict:
        raise ValueError("sharpness_dict must not be empty.")

    optimizer_names = list(sharpness_dict.keys())
    values = [float(sharpness_dict[name]) for name in optimizer_names]
    flattest_index = int(np.argmin(values))

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.bar(optimizer_names, values)
    bars[flattest_index].set_edgecolor("black")
    bars[flattest_index].set_linewidth(2.0)
    ax.annotate(
        "flattest",
        xy=(flattest_index, values[flattest_index]),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_title("Sharpness Estimate by Optimizer", fontsize=16, fontweight="bold")
    ax.set_xlabel("Optimizer", fontsize=13)
    ax.set_ylabel("Sharpness: perturbed loss - original loss", fontsize=13)
    ax.tick_params(axis="x", labelrotation=30, labelsize=11)
    ax.tick_params(axis="y", labelsize=11)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_weight_decay_effect(wd_study_dict: dict[Any, Any], metric: str, save_path: str | Path):
    if not wd_study_dict:
        raise ValueError("wd_study_dict must not be empty.")

    fig, ax = plt.subplots(figsize=(9, 6))
    for weight_decay, logger_or_log in sorted(wd_study_dict.items(), key=lambda item: float(item[0])):
        if hasattr(logger_or_log, "to_dict"):
            log = logger_or_log.to_dict()
        elif isinstance(logger_or_log, dict):
            log = logger_or_log
        else:
            raise TypeError(f"Unsupported weight decay log object: {type(logger_or_log)!r}")
        epochs, values = _metric_series(log, metric)
        ax.plot(epochs, values, marker="o", linewidth=2.2, label=f"wd={float(weight_decay):.0e}")

    ax.set_title(f"Weight Decay Effect on {metric}", fontsize=16, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel(metric, fontsize=13)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10, frameon=True)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def _normalize_logs(logs_dict: dict[str, Any]) -> dict[str, dict[str, Any]]:
    normalized: dict[str, dict[str, Any]] = {}
    for key, value in logs_dict.items():
        if hasattr(value, "to_dict"):
            log = value.to_dict()
        elif isinstance(value, dict):
            log = value
        else:
            raise TypeError(f"Unsupported log object for '{key}': {type(value)!r}")

        optimizer_name = str(log.get("optimizer", key))
        normalized[optimizer_name] = log
    return normalized


def _coerce_report_rows(report_df: Any) -> list[dict[str, Any]]:
    if hasattr(report_df, "to_dict"):
        records = report_df.to_dict(orient="records")
        return [dict(record) for record in records]
    if isinstance(report_df, list):
        return [dict(row) for row in report_df]
    if isinstance(report_df, dict):
        if "summary" in report_df and isinstance(report_df["summary"], list):
            return [dict(row) for row in report_df["summary"]]
        values = list(report_df.values())
        if values and all(isinstance(value, dict) for value in values):
            return [dict(value) for value in values]
    raise TypeError("report_df must be a pandas DataFrame, list of rows, or report dict.")


def _extract_metric(log: dict[str, Any], metric: str) -> float:
    if metric == "best_accuracy":
        _, values = _series(log.get("accuracy", []))
        if not values:
            return float("nan")
        return max(values)

    if metric == "final_train_loss":
        _, values = _series(log.get("train_loss", []))
        return values[-1] if values else float("nan")

    if metric == "final_val_loss":
        _, values = _series(log.get("val_loss", []))
        return values[-1] if values else float("nan")

    if metric == "mean_grad_norm":
        _, values = _series(log.get("grad_norm", []))
        return sum(values) / len(values) if values else float("nan")

    if metric == "max_grad_norm":
        _, values = _series(log.get("grad_norm", []))
        return max(values) if values else float("nan")

    if metric in log:
        value = log[metric]
        if isinstance(value, int | float):
            return float(value)
        if isinstance(value, list):
            _, values = _series(value)
            return values[-1] if values else float("nan")

    raise ValueError(
        f"Metric '{metric}' is not available. Try best_accuracy, final_train_loss, "
        "final_val_loss, mean_grad_norm, or max_grad_norm."
    )


def _metric_series(log: dict[str, Any], metric: str) -> tuple[list[int], list[float]]:
    aliases = {
        "train_loss": "train_loss",
        "val_loss": "val_loss",
        "accuracy": "accuracy",
        "grad_norm": "grad_norm",
        "gradient_norm": "grad_norm",
    }
    key = aliases.get(metric, metric)
    if key not in log:
        available = ", ".join(sorted(log))
        raise ValueError(f"Metric '{metric}' not found. Available metrics: {available}.")
    return _series(log[key])


def _series(entries: list[Any]) -> tuple[list[int], list[float]]:
    epochs: list[int] = []
    values: list[float] = []
    for index, entry in enumerate(entries, start=1):
        if isinstance(entry, dict):
            epochs.append(int(entry.get("epoch", index)))
            values.append(float(entry.get("value", entry.get("total_norm", 0.0))))
        else:
            epochs.append(index)
            values.append(float(entry))
    return epochs, values


def _layer_sort_key(name: str) -> tuple[int, str]:
    parts = name.split(".")
    for part in parts:
        if part.isdigit():
            return int(part), name
    return 10_000, name


def _save_figure(fig, save_path: str | Path, dpi: int = 150) -> None:
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
