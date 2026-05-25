from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a Gradient Dynamics optimizer comparison experiment."
    )
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to the experiment YAML config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from gradient_dynamics.training.benchmarker import BenchmarkRunner
    from gradient_dynamics.utils.config import load_config
    from gradient_dynamics.utils.plotting import plot_all, plot_benchmark_report

    config = load_config(args.config)
    benchmarker = BenchmarkRunner(config)
    loggers = benchmarker.run()
    benchmarker.compare()

    log_dir = config.get("logging", {}).get("output_dir", "logs")
    report_paths = benchmarker.save_report(log_dir)

    figure_dir = f"{log_dir}/figures"
    plot_paths = plot_all(loggers, figure_dir)
    benchmark_plot_paths = plot_benchmark_report(benchmarker.summary_rows, figure_dir)

    print("\nSaved outputs")
    print(f"Benchmark JSON: {report_paths['json']}")
    print(f"Benchmark CSV: {report_paths['csv']}")
    for path in [*plot_paths, *benchmark_plot_paths]:
        print(f"Figure: {path}")


if __name__ == "__main__":
    main()
