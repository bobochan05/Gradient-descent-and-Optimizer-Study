from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconstruct a PCA-projected loss landscape and overlay optimizer trajectories."
    )
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to the experiment config used for training.",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Directory containing logs, trajectories, and pca artifacts. Defaults to config logging.output_dir.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for contour outputs. Defaults to <log-dir>/contours.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from gradient_dynamics.analysis.contour import run_contour_pipeline
    from gradient_dynamics.utils.config import load_config
    from gradient_dynamics.utils.plotting import plot_loss_contour, plot_loss_contour_3d

    config = load_config(args.config)
    log_dir = Path(args.log_dir or config.get("logging", {}).get("output_dir", "logs"))
    output_dir = Path(args.output_dir or (log_dir / "contours"))

    alphas, betas, loss_grid, projected_dict = run_contour_pipeline(
        config=config,
        log_dir=log_dir,
        output_dir=output_dir,
    )

    contour_path = output_dir / "loss_contour_2d.png"
    surface_path = output_dir / "loss_surface_3d.png"
    plot_loss_contour(
        alphas=alphas,
        betas=betas,
        loss_grid=loss_grid,
        projected_dict=projected_dict,
        save_path=contour_path,
        log_scale=bool(config.get("contour", {}).get("log_scale", False)),
        levels=int(config.get("contour", {}).get("levels", 30)),
    )
    plot_loss_contour_3d(alphas, betas, loss_grid, surface_path)

    print("\nLoss landscape reconstruction complete.")
    print(f"Grid data: {output_dir / 'loss_grid.npz'}")
    print(f"Centered projected trajectories: {output_dir / 'projected_trajectories_centered.npz'}")
    print(f"2D contour: {contour_path}")
    print(f"3D surface: {surface_path}")


if __name__ == "__main__":
    main()
