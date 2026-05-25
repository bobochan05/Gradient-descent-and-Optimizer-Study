from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn


def flatten_parameters(model: nn.Module) -> np.ndarray:
    arrays = [
        parameter.detach().cpu().numpy().reshape(-1).copy()
        for parameter in model.parameters()
    ]
    if not arrays:
        return np.array([], dtype=np.float32)
    return np.concatenate(arrays, axis=0)


def unflatten_parameters(flat_params: np.ndarray, model: nn.Module) -> None:
    flat_array = np.asarray(flat_params)
    offset = 0

    with torch.no_grad():
        for parameter in model.parameters():
            num_values = parameter.numel()
            next_offset = offset + num_values
            if next_offset > flat_array.size:
                raise ValueError("Flat parameter array is too short for this model.")

            reshaped = flat_array[offset:next_offset].reshape(tuple(parameter.shape))
            tensor = torch.from_numpy(reshaped).to(
                device=parameter.device,
                dtype=parameter.dtype,
            )
            parameter.copy_(tensor)
            offset = next_offset

    if offset != flat_array.size:
        raise ValueError("Flat parameter array has unused values for this model.")


class TrajectoryLogger:
    def __init__(self, optimizer_name: str, save_every: int = 1) -> None:
        if save_every <= 0:
            raise ValueError("save_every must be a positive integer.")
        self.optimizer_name = optimizer_name
        self.save_every = int(save_every)
        self.vectors: list[np.ndarray] = []
        self.epochs: list[int] = []

    def log(self, model: nn.Module, epoch: int) -> None:
        if epoch % self.save_every == 0:
            self.vectors.append(flatten_parameters(model))
            self.epochs.append(int(epoch))

    def get_trajectory(self) -> np.ndarray:
        if not self.vectors:
            return np.empty((0, 0), dtype=np.float32)
        return np.stack(self.vectors, axis=0)

    def save(self, path: str | Path) -> Path:
        output_path = Path(path)
        if output_path.suffix != ".npz":
            output_path = output_path.with_suffix(".npz")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            output_path,
            optimizer_name=np.array(self.optimizer_name),
            save_every=np.array(self.save_every),
            epochs=np.array(self.epochs, dtype=np.int64),
            trajectory=self.get_trajectory(),
        )
        return output_path

    @classmethod
    def load(cls, path: str | Path) -> "TrajectoryLogger":
        input_path = Path(path)
        with np.load(input_path, allow_pickle=False) as payload:
            optimizer_name = str(payload["optimizer_name"].item())
            save_every = int(payload["save_every"].item())
            logger = cls(optimizer_name=optimizer_name, save_every=save_every)
            logger.epochs = [int(epoch) for epoch in payload["epochs"].tolist()]
            logger.vectors = [
                np.asarray(vector)
                for vector in np.asarray(payload["trajectory"])
            ]
        return logger
