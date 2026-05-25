from __future__ import annotations

import contextlib
import copy
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from gradient_dynamics.analysis.contour import run_contour_pipeline
from gradient_dynamics.training.benchmarker import BenchmarkRunner
from gradient_dynamics.utils.config import load_config
from gradient_dynamics.utils.trajectory_analysis import compute_trajectory_stats, load_all_trajectories


LOG_DIR = Path("logs")
OPTIMIZERS = ["sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam", "adamw"]
DATASETS = ["mnist", "fashion_mnist", "cifar10", "svhn", "cifar100"]
MODELS = ["mlp", "cnn", "deep_mlp"]
SCHEDULERS = ["none", "cosine", "step", "warmup_cosine"]
PAGE_RUN = "\U0001f680 Run Experiment"
PAGE_LOSS = "\U0001f4c9 Loss & Accuracy"
PAGE_GRAD = "\U0001f52c Gradient Analysis"
PAGE_TRAJ = "\U0001f5fa\ufe0f Optimizer Trajectories"
PAGE_LAND = "\U0001f3d4\ufe0f Loss Landscape"
PAGE_REPORT = "\U0001f4ca Benchmark Report"


st.set_page_config(page_title="Gradient Dynamics Dashboard", page_icon="\U0001f4c8", layout="wide")


def main() -> None:
    st.session_state.setdefault("last_run_summary", [])
    st.session_state.setdefault("last_run_logs", {})

    st.sidebar.title("Gradient Dynamics")
    page = st.sidebar.radio("Navigate", [PAGE_RUN, PAGE_LOSS, PAGE_GRAD, PAGE_TRAJ, PAGE_LAND, PAGE_REPORT])
    st.title("Gradient Dynamics & Optimizer Study")
    st.caption("Interactive dashboard for optimizer geometry, diagnostics, and landscape analysis.")

    if page == PAGE_RUN:
        page_run_experiment()
    elif page == PAGE_LOSS:
        page_loss_accuracy()
    elif page == PAGE_GRAD:
        page_gradient_analysis()
    elif page == PAGE_TRAJ:
        page_optimizer_trajectories()
    elif page == PAGE_LAND:
        page_loss_landscape()
    elif page == PAGE_REPORT:
        page_benchmark_report()


def page_run_experiment() -> None:
    st.header("Run Experiment")
    controls, preview = st.columns([0.38, 0.62], gap="large")

    with controls:
        dataset = st.selectbox("Dataset", DATASETS)
        model_type = st.selectbox("Model type", MODELS)
        st.markdown("Optimizers")
        optimizers = []
        for index, name in enumerate(OPTIMIZERS):
            default = name in {"sgd", "momentum", "adam"}
            if st.checkbox(name, value=default, key=f"optimizer_{index}_{name}"):
                optimizers.append(name)
        epochs = st.slider("Epochs", 1, 100, 5)
        batch_size = st.selectbox("Batch size", [32, 64, 128, 256], index=1)
        learning_rate = st.number_input("Learning rate", 1e-6, 1.0, 0.001, step=0.001, format="%.6f")
        seed = int(st.number_input("Seed", 0, 999999, 42, step=1))
        scheduler = st.selectbox("Scheduler", SCHEDULERS)

    config = build_ui_config(dataset, model_type, optimizers, epochs, batch_size, learning_rate, seed, scheduler)

    with preview:
        st.subheader("Experiment Config")
        st.json(config, expanded=False)
        progress = st.progress(0)
        status = st.empty()

        if st.button("Run Experiment", type="primary", disabled=not optimizers):
            try:
                progress.progress(5)
                status.info("Preparing experiment...")
                runner = BenchmarkRunner(config)
                progress.progress(15)
                with contextlib.redirect_stdout(StreamlitStatusWriter(status)):
                    print("Training optimizers...")
                    loggers = runner.run()
                    progress.progress(85)
                    print("Saving benchmark report...")
                    runner.compare()
                    runner.save_report(config["logging"]["output_dir"])
                st.session_state.last_run_logs = loggers
                st.session_state.last_run_summary = runner.summary_rows
                progress.progress(100)
                status.success("Experiment complete.")
            except Exception as exc:
                progress.progress(0)
                status.error(f"Experiment failed: {exc}")
                raise

        if st.session_state.last_run_summary:
            st.subheader("Last Run Summary")
            st.dataframe(st.session_state.last_run_summary, use_container_width=True)


def page_loss_accuracy() -> None:
    st.header("Loss & Accuracy")
    logs = load_metric_logs(LOG_DIR)
    if not logs:
        show_missing("No metric logs found. Run an experiment first.")
        return

    selected = st.multiselect("Optimizers", sorted(logs), default=sorted(logs))
    if not selected:
        st.info("Select at least one optimizer.")
        return
    max_epoch = max(max_epoch_in_log(logs[name]) for name in selected)
    epoch_range = st.slider("Epoch range", 1, max_epoch, (1, max_epoch))
    selected_logs = {name: logs[name] for name in selected}
    st.plotly_chart(loss_figure(selected_logs, epoch_range), use_container_width=True)
    st.plotly_chart(metric_figure(selected_logs, "accuracy", "Validation Accuracy", epoch_range), use_container_width=True)


def page_gradient_analysis() -> None:
    st.header("Gradient Analysis")
    logs = load_metric_logs(LOG_DIR)
    if not logs:
        show_missing("No metric logs found. Run an experiment first.")
        return

    selected = st.multiselect("Optimizers", sorted(logs), default=sorted(logs))
    if not selected:
        st.info("Select at least one optimizer.")
        return
    selected_logs = {name: logs[name] for name in selected}
    st.plotly_chart(metric_figure(selected_logs, "grad_norm", "Gradient Norm During Training", None, log_y=True), use_container_width=True)

    st.subheader("Per-Layer Gradient Norms")
    optimizer = st.selectbox("Optimizer", selected)
    entries = logs[optimizer].get("per_layer_grad_norms", [])
    if entries:
        epochs = [int(entry.get("epoch", i + 1)) for i, entry in enumerate(entries)]
        epoch = st.slider("Epoch", min(epochs), max(epochs), max(epochs))
        entry = next((item for item in entries if int(item.get("epoch", -1)) == epoch), entries[-1])
        st.plotly_chart(per_layer_figure(entry.get("value", {}), optimizer, epoch), use_container_width=True)
    else:
        st.info("Per-layer gradient logs are not available.")

    st.subheader("Gradient Health")
    st.dataframe(gradient_health_rows(selected_logs), use_container_width=True)


def page_optimizer_trajectories() -> None:
    st.header("Optimizer Trajectories")
    projected = load_projected_trajectories(LOG_DIR)
    trajectories = load_raw_trajectories(LOG_DIR)

    if projected:
        selected = st.multiselect("Projected optimizers", sorted(projected), default=sorted(projected))
        st.plotly_chart(pca_trajectory_figure({name: projected[name] for name in selected}), use_container_width=True)
    else:
        show_missing("No PCA projections found under logs/pca/. Run Phase 7 PCA projection first.")

    variance = load_explained_variance(LOG_DIR)
    if variance is not None:
        st.plotly_chart(explained_variance_figure(variance), use_container_width=True)
    else:
        st.info("Explained variance metadata was not found.")

    if trajectories:
        stats = compute_trajectory_stats(trajectories)
        st.subheader("Trajectory Stats")
        st.dataframe([{"optimizer": name, **values} for name, values in stats.items()], use_container_width=True)


def page_loss_landscape() -> None:
    st.header("Loss Landscape")
    config = safe_load_config("configs/default.yaml")
    grid_resolution = st.slider("Grid resolution", 10, 50, 20)
    grid_range = st.slider("Grid range", 0.5, 3.0, 1.0, step=0.1)

    if st.button("Reconstruct Landscape", type="primary"):
        run_config = copy.deepcopy(config)
        run_config.setdefault("contour", {})
        run_config["contour"]["grid_resolution"] = int(grid_resolution)
        run_config["contour"]["grid_range"] = float(grid_range)
        with st.spinner("Reconstructing landscape..."):
            try:
                run_contour_pipeline(run_config, LOG_DIR, LOG_DIR / "contours")
                st.success("Landscape reconstruction complete.")
            except Exception as exc:
                st.error(f"Could not reconstruct landscape: {exc}")

    contour = load_contour_data(LOG_DIR)
    if contour is None:
        show_missing("No contour grid found. Reconstruct the landscape after PCA artifacts exist.")
        return
    alphas, betas, loss_grid, projected = contour
    st.plotly_chart(contour_figure(alphas, betas, loss_grid, projected), use_container_width=True)
    st.plotly_chart(surface_figure(alphas, betas, loss_grid), use_container_width=True)


def page_benchmark_report() -> None:
    st.header("Benchmark Report")
    rows = load_csv_rows(LOG_DIR / "benchmark_report.csv")
    if not rows:
        show_missing("No benchmark_report.csv found. Run an experiment first.")
        return

    st.dataframe(rows, use_container_width=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.plotly_chart(report_bar(rows, "best_accuracy", "Best Accuracy"), use_container_width=True)
    with col2:
        st.plotly_chart(report_bar(rows, "epoch_of_best_accuracy", "Convergence Speed"), use_container_width=True)
    with col3:
        st.plotly_chart(report_bar(rows, "mean_grad_norm", "Mean Gradient Norm"), use_container_width=True)

    sharpness_path = LOG_DIR / "advanced" / "sharpness_report.json"
    if sharpness_path.exists():
        sharpness = json.loads(sharpness_path.read_text(encoding="utf-8"))
        st.subheader("Sharpness Comparison")
        st.plotly_chart(sharpness_bar(sharpness), use_container_width=True)
    else:
        st.info("Sharpness report not found. Run advanced_analysis.py to generate it.")

    csv_path = LOG_DIR / "benchmark_report.csv"
    st.download_button("Download CSV Report", csv_path.read_text(encoding="utf-8"), "benchmark_report.csv", "text/csv")


def build_ui_config(dataset: str, model_type: str, optimizers: list[str], epochs: int, batch_size: int, lr: float, seed: int, scheduler: str) -> dict[str, Any]:
    channels = 1 if dataset in {"mnist", "fashion_mnist"} else 3
    size = 28 if channels == 1 else 32
    classes = 100 if dataset == "cifar100" else 10
    input_dim = channels * size * size

    if model_type == "cnn":
        model = {
            "type": "cnn",
            "in_channels": channels,
            "conv_layers": [
                {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1, "pool": True},
                {"out_channels": 64, "kernel_size": 3, "stride": 1, "padding": 1, "pool": True},
            ],
            "fc_dims": [128],
            "output_dim": classes,
            "activation": "relu",
            "dropout": 0.25,
        }
    elif model_type == "deep_mlp":
        model = {
            "type": "deep_mlp",
            "input_dim": input_dim,
            "hidden_dims": [512, 512, 256, 256, 128],
            "output_dim": classes,
            "activation": "relu",
            "dropout": 0.2,
            "use_batchnorm": True,
            "use_residual": True,
        }
    else:
        model = {"type": "mlp", "input_dim": input_dim, "hidden_dims": [256, 128], "output_dim": classes, "activation": "relu", "dropout": 0.0}

    training = {"epochs": epochs, "batch_size": batch_size, "num_workers": 2, "learning_rate": lr, "seed": seed, "device": "auto"}
    if scheduler != "none":
        training["scheduler"] = scheduler

    return {
        "dataset": {"name": dataset, "data_dir": "data", "val_split": 0.1},
        "model": model,
        "training": training,
        "optimizers": [{"name": name, "learning_rate": lr, "weight_decay": 0.01 if name == "adamw" else 0.0} for name in optimizers],
        "logging": {"output_dir": "logs", "save_params_every": 1, "save_metrics": True, "save_parameter_trajectories": True, "save_config": True},
        "contour": {"grid_range": 1.0, "grid_resolution": 30, "max_batches": 50, "log_scale": False, "levels": 30},
        "sharpness": {"rho": 0.05, "num_batches": 20},
    }


def load_metric_logs(log_dir: Path) -> dict[str, dict[str, Any]]:
    logs = {}
    for path in sorted(log_dir.glob("*_metrics.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        logs[str(payload.get("optimizer", path.stem.replace("_metrics", "")))] = payload
    return logs


def load_raw_trajectories(log_dir: Path) -> dict[str, np.ndarray]:
    try:
        return load_all_trajectories(log_dir)
    except Exception:
        return {}


def load_projected_trajectories(log_dir: Path) -> dict[str, np.ndarray]:
    pca_dir = log_dir / "pca"
    contour_path = log_dir / "contours" / "projected_trajectories_centered.npz"
    for path in (pca_dir / "projected_trajectories.npz", contour_path):
        if path.exists():
            with np.load(path, allow_pickle=False) as payload:
                return {key.replace("_projected", ""): np.asarray(payload[key]) for key in payload.files}
    projected = {}
    if pca_dir.exists():
        for path in sorted(pca_dir.glob("*_projected.npz")):
            with np.load(path, allow_pickle=False) as payload:
                key = "projected" if "projected" in payload.files else payload.files[0]
                projected[path.stem.replace("_projected", "")] = np.asarray(payload[key])
    return projected


def load_explained_variance(log_dir: Path) -> np.ndarray | None:
    pca_dir = log_dir / "pca"
    for path in (pca_dir / "metadata.json", pca_dir / "pca_metadata.json"):
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            for key in ("explained_variance_ratio", "explained_variance_ratio_"):
                if key in payload:
                    return np.asarray(payload[key], dtype=float)
    return None


def load_contour_data(log_dir: Path):
    grid_path = log_dir / "contours" / "loss_grid.npz"
    projected_path = log_dir / "contours" / "projected_trajectories_centered.npz"
    if not grid_path.exists():
        return None
    with np.load(grid_path, allow_pickle=False) as payload:
        alphas, betas, loss_grid = np.asarray(payload["alphas"]), np.asarray(payload["betas"]), np.asarray(payload["loss_grid"])
    projected = {}
    if projected_path.exists():
        with np.load(projected_path, allow_pickle=False) as payload:
            projected = {key: np.asarray(payload[key]) for key in payload.files}
    return alphas, betas, loss_grid, projected


def load_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def safe_load_config(path: str) -> dict[str, Any]:
    try:
        return load_config(path)
    except Exception:
        return build_ui_config("mnist", "mlp", ["sgd", "adam"], 5, 64, 0.001, 42, "none")


def metric_series(log: dict[str, Any], key: str) -> tuple[list[int], list[float]]:
    epochs, values = [], []
    for index, entry in enumerate(log.get(key, []), start=1):
        if isinstance(entry, dict):
            epochs.append(int(entry.get("epoch", index)))
            values.append(float(entry.get("value", 0.0)))
        else:
            epochs.append(index)
            values.append(float(entry))
    return epochs, values


def max_epoch_in_log(log: dict[str, Any]) -> int:
    epochs = []
    for key in ("train_loss", "val_loss", "accuracy", "grad_norm"):
        metric_epochs, _ = metric_series(log, key)
        epochs.extend(metric_epochs)
    return max(epochs) if epochs else 1


def filter_range(epochs: list[int], values: list[float], epoch_range: tuple[int, int] | None):
    if epoch_range is None:
        return epochs, values
    start, end = epoch_range
    pairs = [(epoch, value) for epoch, value in zip(epochs, values) if start <= epoch <= end]
    return ([p[0] for p in pairs], [p[1] for p in pairs]) if pairs else ([], [])


def loss_figure(logs: dict[str, dict[str, Any]], epoch_range: tuple[int, int]) -> go.Figure:
    fig = go.Figure()
    for optimizer, log in logs.items():
        fig.add_trace(go.Scatter(**xy(metric_series(log, "train_loss"), epoch_range), mode="lines+markers", name=f"{optimizer} train"))
        fig.add_trace(go.Scatter(**xy(metric_series(log, "val_loss"), epoch_range), mode="lines+markers", name=f"{optimizer} val", line={"dash": "dash"}))
    fig.update_layout(title="Loss Curves", xaxis_title="Epoch", yaxis_title="Loss", hovermode="x unified")
    return fig


def metric_figure(logs: dict[str, dict[str, Any]], metric: str, title: str, epoch_range: tuple[int, int] | None, log_y: bool = False) -> go.Figure:
    fig = go.Figure()
    for optimizer, log in logs.items():
        fig.add_trace(go.Scatter(**xy(metric_series(log, metric), epoch_range), mode="lines+markers", name=optimizer))
    fig.update_layout(title=title, xaxis_title="Epoch", yaxis_title=metric, hovermode="x unified")
    if log_y:
        fig.update_yaxes(type="log")
    return fig


def xy(series: tuple[list[int], list[float]], epoch_range: tuple[int, int] | None):
    epochs, values = filter_range(series[0], series[1], epoch_range)
    return {"x": epochs, "y": values}


def per_layer_figure(values: dict[str, float], optimizer: str, epoch: int) -> go.Figure:
    items = sorted(values.items())
    fig = go.Figure(go.Bar(x=[float(v) for _, v in items], y=[k for k, _ in items], orientation="h"))
    fig.update_layout(title=f"Per-Layer Gradient Norms - {optimizer} - Epoch {epoch}", xaxis_title="Gradient norm", yaxis_title="Layer")
    return fig


def gradient_health_rows(logs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for optimizer, log in logs.items():
        _, values = metric_series(log, "grad_norm")
        rows.append({
            "optimizer": optimizer,
            "final_grad_norm": values[-1] if values else float("nan"),
            "min_grad_norm": min(values) if values else float("nan"),
            "max_grad_norm": max(values) if values else float("nan"),
            "vanishing_warning": any(v < 1e-4 for v in values),
            "exploding_warning": any(v > 100.0 for v in values),
        })
    return rows


def pca_trajectory_figure(projected: dict[str, np.ndarray]) -> go.Figure:
    fig = go.Figure()
    for optimizer, points in projected.items():
        arr = np.asarray(points)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            fig.add_trace(go.Scatter(x=arr[:, 0], y=arr[:, 1], mode="lines+markers", name=optimizer))
            fig.add_trace(go.Scatter(x=[arr[0, 0]], y=[arr[0, 1]], mode="markers", name=f"{optimizer} start", marker={"symbol": "circle", "size": 10}))
            fig.add_trace(go.Scatter(x=[arr[-1, 0]], y=[arr[-1, 1]], mode="markers", name=f"{optimizer} end", marker={"symbol": "star", "size": 14}))
    fig.update_layout(title="PCA Optimizer Trajectories", xaxis_title="PC1", yaxis_title="PC2")
    return fig


def explained_variance_figure(values: np.ndarray) -> go.Figure:
    fig = go.Figure(go.Bar(x=list(range(1, len(values) + 1)), y=values))
    fig.update_layout(title="PCA Explained Variance", xaxis_title="Principal Component", yaxis_title="Explained variance ratio")
    return fig


def contour_figure(alphas: np.ndarray, betas: np.ndarray, loss_grid: np.ndarray, projected: dict[str, np.ndarray]) -> go.Figure:
    fig = go.Figure(go.Contour(x=alphas, y=betas, z=loss_grid, colorscale="Viridis", colorbar={"title": "Loss"}))
    for optimizer, points in projected.items():
        arr = np.asarray(points)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            fig.add_trace(go.Scatter(x=arr[:, 0], y=arr[:, 1], mode="lines+markers", name=optimizer))
    fig.update_layout(title="Loss Landscape (PCA Projection) with Optimizer Trajectories", xaxis_title="PC1 direction", yaxis_title="PC2 direction")
    return fig


def surface_figure(alphas: np.ndarray, betas: np.ndarray, loss_grid: np.ndarray) -> go.Figure:
    fig = go.Figure(go.Surface(x=alphas, y=betas, z=loss_grid, colorscale="Viridis"))
    fig.update_layout(title="3D Loss Surface (PCA Projection)", scene={"xaxis_title": "PC1", "yaxis_title": "PC2", "zaxis_title": "Loss"})
    return fig


def report_bar(rows: list[dict[str, Any]], metric: str, title: str) -> go.Figure:
    fig = go.Figure(go.Bar(x=[r["optimizer"] for r in rows], y=[float(r.get(metric, 0.0)) for r in rows]))
    fig.update_layout(title=title, xaxis_title="Optimizer", yaxis_title=metric)
    return fig


def sharpness_bar(sharpness: dict[str, float]) -> go.Figure:
    fig = go.Figure(go.Bar(x=list(sharpness), y=[float(v) for v in sharpness.values()]))
    fig.update_layout(title="Sharpness Comparison", xaxis_title="Optimizer", yaxis_title="Sharpness")
    return fig


def show_missing(message: str) -> None:
    st.info(message)
    st.code("python run_experiment.py --config configs/default.yaml", language="powershell")


class StreamlitStatusWriter:
    def __init__(self, placeholder) -> None:
        self.placeholder = placeholder
        self.buffer = ""

    def write(self, text: str) -> int:
        self.buffer += text
        lines = [line for line in self.buffer.splitlines() if line.strip()]
        if lines:
            self.placeholder.text(lines[-1][-1000:])
        return len(text)

    def flush(self) -> None:
        return None


if __name__ == "__main__":
    main()
