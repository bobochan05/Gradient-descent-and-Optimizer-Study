from __future__ import annotations

import argparse
from pathlib import Path

from gradient_dynamics.analysis.pca import print_pca_summary, run_pca_pipeline
from gradient_dynamics.utils.plotting import (
    plot_pca_explained_variance,
    plot_pca_trajectories,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit PCA on logged optimizer trajectories and save 2D projections."
    )
    parser.add_argument("--log-dir", default="logs", help="Directory containing trajectory logs.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for PCA artifacts. Defaults to <log-dir>/pca.",
    )
    parser.add_argument(
        "--n-components",
        type=int,
        default=2,
        help="Number of PCA components to fit. Use 2 for contour reconstruction.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_dir = Path(args.log_dir)
    output_dir = Path(args.output_dir) if args.output_dir else log_dir / "pca"
    figure_dir = log_dir / "figures"

    _, projected, metadata = run_pca_pipeline(
        log_dir=log_dir,
        output_dir=output_dir,
        n_components=args.n_components,
    )
    print_pca_summary(metadata)

    trajectory_plot = figure_dir / "pca_optimizer_trajectories.png"
    variance_plot = figure_dir / "pca_explained_variance.png"
    plot_pca_trajectories(projected, trajectory_plot)
    plot_pca_explained_variance(metadata, variance_plot)

    print(f"Saved PCA artifacts to: {output_dir}")
    print(f"Saved figure: {trajectory_plot}")
    print(f"Saved figure: {variance_plot}")


if __name__ == "__main__":
    main()
