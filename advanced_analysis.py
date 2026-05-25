from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run advanced optimizer analysis tools.")
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to the experiment config.",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Directory containing existing logs and trajectories. Defaults to config logging.output_dir.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for advanced analysis outputs. Defaults to <log-dir>/advanced.",
    )
    parser.add_argument(
        "--wd-values",
        nargs="*",
        type=float,
        default=[0.0, 1e-4, 1e-3, 1e-2],
        help="Weight decay values for the Adam sweep.",
    )
    return parser.parse_args()


def load_logs(log_dir: str | Path) -> dict[str, dict[str, object]]:
    log_path = Path(log_dir)
    logs: dict[str, dict[str, object]] = {}
    for path in sorted(log_path.glob("*_metrics.json")):
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        optimizer_name = str(payload.get("optimizer", path.stem.replace("_metrics", "")))
        logs[optimizer_name] = payload
    if not logs:
        raise FileNotFoundError(f"No optimizer metric logs found in {log_path}")
    return logs


def main() -> None:
    args = parse_args()

    import torch
    from torch import nn

    from gradient_dynamics.analysis.sharpness import (
        compare_sharpness_across_optimizers,
        print_sharpness_report,
    )
    from gradient_dynamics.analysis.weight_decay_study import run_weight_decay_study
    from gradient_dynamics.data.dataset_info import get_dataset_info
    from gradient_dynamics.data.loader import load_dataset
    from gradient_dynamics.models.factory import build_model
    from gradient_dynamics.utils.config import load_config
    from gradient_dynamics.utils.plotting import (
        plot_learning_rate_schedule,
        plot_sharpness_comparison,
        plot_weight_decay_effect,
    )
    from gradient_dynamics.utils.trajectory_analysis import load_all_trajectories

    config = load_config(args.config)
    log_dir = Path(args.log_dir or config.get("logging", {}).get("output_dir", "logs"))
    output_dir = Path(args.output_dir or (log_dir / "advanced"))
    output_dir.mkdir(parents=True, exist_ok=True)

    logs = load_logs(log_dir)
    lr_plot = output_dir / "learning_rate_schedule.png"
    plot_learning_rate_schedule(logs, lr_plot)

    trajectories = load_all_trajectories(log_dir)
    _, val_loader, metadata = load_dataset(config)
    dataset_info = get_dataset_info(str(config["dataset"].get("name", "mnist")))
    model = build_model(
        config,
        tuple(metadata.get("input_shape", dataset_info["input_shape"])),
        int(metadata.get("num_classes", dataset_info["num_classes"])),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = nn.CrossEntropyLoss()

    sharpness = compare_sharpness_across_optimizers(
        trajectories_dict=trajectories,
        model=model,
        loader=val_loader,
        criterion=criterion,
        device=device,
        config=config,
    )
    print_sharpness_report(sharpness)
    sharpness_json = output_dir / "sharpness_report.json"
    with sharpness_json.open("w", encoding="utf-8") as file:
        json.dump(sharpness, file, indent=2)
    sharpness_plot = output_dir / "sharpness_comparison.png"
    plot_sharpness_comparison(sharpness, sharpness_plot)

    wd_results = run_weight_decay_study(config, wd_values=args.wd_values)
    wd_json = output_dir / "weight_decay_study.json"
    with wd_json.open("w", encoding="utf-8") as file:
        json.dump(
            {
                str(weight_decay): logger.to_dict()
                for weight_decay, logger in wd_results.items()
            },
            file,
            indent=2,
        )
    wd_plot = output_dir / "weight_decay_accuracy.png"
    plot_weight_decay_effect(wd_results, "accuracy", wd_plot)

    print("\nAdvanced analysis complete.")
    print(f"Learning-rate plot: {lr_plot}")
    print(f"Sharpness JSON: {sharpness_json}")
    print(f"Sharpness plot: {sharpness_plot}")
    print(f"Weight-decay JSON: {wd_json}")
    print(f"Weight-decay plot: {wd_plot}")


if __name__ == "__main__":
    main()
