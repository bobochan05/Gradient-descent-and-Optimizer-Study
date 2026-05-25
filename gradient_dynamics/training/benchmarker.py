from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any

from gradient_dynamics.training.engine import run_experiment
from gradient_dynamics.training.gradient_diagnostics import (
    detect_exploding_gradients,
    detect_vanishing_gradients,
)
from gradient_dynamics.training.logger import MetricLogger


class BenchmarkRunner:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.loggers: dict[str, MetricLogger] = {}
        self.summary_rows: list[dict[str, Any]] = []

    def run(self) -> dict[str, MetricLogger]:
        self.loggers = run_experiment(self.config)
        self.summary_rows = self._build_summary_rows()
        return self.loggers

    def compare(self) -> None:
        self.summary_rows = self._build_summary_rows()
        print("\nBenchmark Comparison")
        print("-" * 142)
        print(
            f"{'Optimizer':<14}"
            f"{'Train Loss':>13}"
            f"{'Val Loss':>13}"
            f"{'Best Acc':>12}"
            f"{'Best Ep':>9}"
            f"{'Mean Grad':>13}"
            f"{'Max Grad':>13}"
            f"{'Vanishing':>12}"
            f"{'Exploding':>12}"
        )

        for row in self.summary_rows:
            print(
                f"{row['optimizer']:<14}"
                f"{row['final_train_loss']:>13.6f}"
                f"{row['final_val_loss']:>13.6f}"
                f"{row['best_accuracy']:>12.6f}"
                f"{row['epoch_of_best_accuracy']:>9}"
                f"{row['mean_grad_norm']:>13.6f}"
                f"{row['max_grad_norm']:>13.6f}"
                f"{str(row['vanishing_detected']):>12}"
                f"{str(row['exploding_detected']):>12}"
            )

    def save_report(self, output_path: str | Path) -> dict[str, Path]:
        if not self.summary_rows:
            self.summary_rows = self._build_summary_rows()

        output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / "benchmark_report.json"
        csv_path = output_dir / "benchmark_report.csv"

        report = {
            "config": self.config,
            "summary": self.summary_rows,
            "metrics": {
                optimizer_name: logger.to_dict()
                for optimizer_name, logger in self.loggers.items()
            },
        }

        with json_path.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=2)

        fieldnames = [
            "optimizer",
            "final_train_loss",
            "final_val_loss",
            "best_accuracy",
            "epoch_of_best_accuracy",
            "mean_grad_norm",
            "max_grad_norm",
            "vanishing_detected",
            "exploding_detected",
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.summary_rows)

        print(f"Saved benchmark JSON: {json_path}")
        print(f"Saved benchmark CSV: {csv_path}")
        return {"json": json_path, "csv": csv_path}

    def _build_summary_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for optimizer_name, logger in self.loggers.items():
            accuracy_entries = logger.accuracy
            grad_norm_values = _values(logger.grad_norm)
            best_accuracy_entry = max(
                accuracy_entries,
                key=lambda entry: float(entry["value"]),
                default={"epoch": 0, "value": float("nan")},
            )

            rows.append(
                {
                    "optimizer": optimizer_name,
                    "final_train_loss": MetricLogger._latest(logger.train_loss),
                    "final_val_loss": MetricLogger._latest(logger.val_loss),
                    "best_accuracy": float(best_accuracy_entry["value"]),
                    "epoch_of_best_accuracy": int(best_accuracy_entry["epoch"]),
                    "mean_grad_norm": mean(grad_norm_values) if grad_norm_values else float("nan"),
                    "max_grad_norm": max(grad_norm_values) if grad_norm_values else float("nan"),
                    "vanishing_detected": any(
                        detect_vanishing_gradients(value) for value in grad_norm_values
                    ),
                    "exploding_detected": any(
                        detect_exploding_gradients(value) for value in grad_norm_values
                    ),
                }
            )
        return rows


def _values(entries: list[dict[str, float | int]]) -> list[float]:
    return [float(entry["value"]) for entry in entries]
