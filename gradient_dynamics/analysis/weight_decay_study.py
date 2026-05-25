from __future__ import annotations

from copy import deepcopy
from typing import Any

from gradient_dynamics.training.engine import run_experiment
from gradient_dynamics.training.logger import MetricLogger


def run_weight_decay_study(
    config: dict[str, Any],
    wd_values: list[float] | None = None,
) -> dict[float, MetricLogger]:
    values = wd_values if wd_values is not None else [0.0, 1e-4, 1e-3, 1e-2]
    results: dict[float, MetricLogger] = {}

    for weight_decay in values:
        study_config = deepcopy(config)
        study_config["optimizers"] = [
            {
                "name": "adam",
                "learning_rate": study_config.get("training", {}).get("learning_rate", 0.001),
                "weight_decay": float(weight_decay),
            }
        ]
        logging_config = study_config.setdefault("logging", {})
        base_log_dir = str(logging_config.get("output_dir", "logs"))
        safe_value = _format_weight_decay(weight_decay)
        logging_config["output_dir"] = f"{base_log_dir}/advanced/weight_decay/{safe_value}"

        loggers = run_experiment(study_config)
        results[float(weight_decay)] = loggers["adam"]

    return results


def _format_weight_decay(value: float) -> str:
    return f"wd_{value:.0e}".replace("+", "").replace("-", "m")
