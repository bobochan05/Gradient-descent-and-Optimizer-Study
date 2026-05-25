from __future__ import annotations

import json
from pathlib import Path


class MetricLogger:
    def __init__(self, optimizer_name: str, log_dir: str | Path) -> None:
        self.optimizer_name = optimizer_name
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.train_loss: list[dict[str, float | int]] = []
        self.val_loss: list[dict[str, float | int]] = []
        self.accuracy: list[dict[str, float | int]] = []
        self.grad_norm: list[dict[str, float | int]] = []
        self.learning_rate: list[dict[str, float | int]] = []
        self.per_layer_grad_norms: list[dict[str, object]] = []
        self.trajectory_file: str | None = None

    def log_train(
        self,
        epoch: int,
        loss: float,
        grad_norm: float,
        per_layer_norms: dict[str, float] | None = None,
    ) -> None:
        self.train_loss.append({"epoch": epoch, "value": float(loss)})
        self.grad_norm.append({"epoch": epoch, "value": float(grad_norm)})
        self.per_layer_grad_norms.append(
            {
                "epoch": epoch,
                "value": {
                    name: float(norm)
                    for name, norm in (per_layer_norms or {}).items()
                },
            }
        )

    def log_val(self, epoch: int, loss: float, accuracy: float) -> None:
        self.val_loss.append({"epoch": epoch, "value": float(loss)})
        self.accuracy.append({"epoch": epoch, "value": float(accuracy)})

    def log_learning_rate(self, epoch: int, learning_rate: float) -> None:
        self.learning_rate.append({"epoch": epoch, "value": float(learning_rate)})

    def log_trajectory_file(self, path: str | Path) -> None:
        self.trajectory_file = str(path)

    def save(self, filename: str) -> Path:
        output_path = self.log_dir / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(self.to_dict(), file, indent=2)
        return output_path

    def summary(self) -> None:
        final_train_loss = self._latest(self.train_loss)
        final_val_loss = self._latest(self.val_loss)
        final_accuracy = self._latest(self.accuracy)
        final_grad_norm = self._latest(self.grad_norm)

        print(f"\nMetrics for {self.optimizer_name}")
        print("-" * 72)
        print(f"{'Optimizer':<16}{'Train Loss':>14}{'Val Loss':>14}{'Accuracy':>14}{'Grad Norm':>14}")
        print(
            f"{self.optimizer_name:<16}"
            f"{final_train_loss:>14.6f}"
            f"{final_val_loss:>14.6f}"
            f"{final_accuracy:>14.6f}"
            f"{final_grad_norm:>14.6f}"
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "optimizer": self.optimizer_name,
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "accuracy": self.accuracy,
            "grad_norm": self.grad_norm,
            "learning_rate": self.learning_rate,
            "per_layer_grad_norms": self.per_layer_grad_norms,
            "trajectory_file": self.trajectory_file,
        }

    @staticmethod
    def _latest(values: list[dict[str, float | int]]) -> float:
        if not values:
            return float("nan")
        return float(values[-1]["value"])
