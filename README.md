# Gradient Dynamics & Optimizer Study

> A research framework for studying the **geometry of optimization** in neural networks —
> not just training accuracy, but *how* different optimizers navigate the loss landscape.

---

## What This Project Actually Is

Most ML projects treat the optimizer as a black box. You pick Adam, it converges, done.

This project opens that black box.

The core insight driving everything here:

> **The loss landscape is determined by the model + dataset + loss function.
> The optimizer does not define the contours — it only defines the trajectory through them.**

That means: same model, same dataset, same initialization → same loss surface.
But SGD, Adam, and RMSProp each carve a *different path* through it.

This framework makes those paths visible. It records optimizer trajectories through parameter space, projects them into 2D using PCA, reconstructs the loss landscape around them, and overlays the paths on a contour map — so you can *see* why Adam converges faster, why SGD sometimes generalizes better, and what "sharp vs flat minima" actually looks like.

---

## Key Capabilities

| Capability | Description |
|---|---|
| Multi-optimizer training | SGD, Momentum, Nesterov, AdaGrad, RMSProp, Adam, AdamW |
| Gradient diagnostics | Total norm, per-layer norms, vanishing/exploding detection |
| Parameter trajectory logging | Records optimizer path through weight space |
| PCA projection | Projects high-dimensional trajectories into 2D shared space |
| Loss contour reconstruction | Evaluates loss on a 2D grid around the optimum |
| Optimizer overlay plots | Visualizes all optimizer paths on the same contour map |
| Sharpness estimation | SAM-style proxy for sharp vs flat minima comparison |
| Streamlit dashboard | Interactive UI for experiments and visualization |

---

## The Core Visualization

The flagship output of this project is the **loss contour plot with optimizer overlays**:

```
Loss
 ^
 |    [sharp region]
 |   ___
 |  /   \        SGD ------>*
 | /     \      /
 |/  Adam \----/
 +-------------------> PC1 direction
```

- The **contour** is the shared loss surface (same for all optimizers)
- Each **path** is a different optimizer's trajectory through it
- The **axes** are PCA directions extracted from the combined trajectories
- This is a 2D projection of a potentially 100,000+ dimensional space

> **Scientific note:** This is always a projection, never the true surface. PCA directions represent maximum variance in optimizer trajectories, not interpretable parameters. Every plot includes this caveat.

---

## Project Structure

```
gradient_dynamics/
│
├── configs/                        # Experiment configuration files
│   ├── default.yaml                # MNIST + MLP + SGD/Adam baseline
│   ├── cnn_mnist.yaml              # CNN on MNIST
│   ├── deep_mlp_mnist.yaml         # Deep MLP with residual connections
│   ├── cifar10_cnn.yaml            # CNN on CIFAR-10
│   └── cifar100_cnn.yaml           # CNN on CIFAR-100
│
├── data/                           # Dataset loading and preprocessing
│   ├── loader.py                   # load_dataset() — routes to correct dataset
│   └── dataset_info.py             # DATASET_REGISTRY, difficulty tiers
│
├── models/                         # Neural network architectures
│   ├── mlp.py                      # Configurable MLP
│   ├── cnn.py                      # Configurable CNN
│   ├── deep_mlp.py                 # Deep MLP with BatchNorm + residual
│   └── factory.py                  # build_model() — routes to correct architecture
│
├── optimizers/
│   └── factory.py                  # build_optimizer() — all 7 optimizers
│
├── training/
│   ├── engine.py                   # run_experiment(), train_one_epoch(), validate()
│   ├── logger.py                   # MetricLogger — tracks all metrics per optimizer
│   ├── gradient_diagnostics.py     # Norm computation, vanishing/exploding detection
│   ├── trajectory.py               # TrajectoryLogger, flatten/unflatten parameters
│   ├── benchmarker.py              # BenchmarkRunner — comparison table + CSV report
│   └── schedulers.py               # LR schedules: cosine, step, warmup_cosine
│
├── analysis/
│   ├── pca_projection.py           # PCA pipeline: stack → fit → project → save
│   ├── contour.py                  # Loss grid reconstruction pipeline
│   ├── sharpness.py                # SAM-style sharpness estimation
│   └── weight_decay_study.py       # Weight decay ablation study
│
├── utils/
│   ├── config.py                   # load_config(), merge_config()
│   ├── reproducibility.py          # set_seed() — enforces identical initialization
│   ├── plotting.py                 # All matplotlib figures (15+ plot functions)
│   └── trajectory_utils.py         # load_all_trajectories(), path length, tortuosity
│
├── docs/
│   ├── methodology.md              # Deep technical documentation
│   ├── optimizer_guide.md          # Math + intuition for each optimizer
│   └── results_interpretation.md  # How to read every visualization
│
├── logs/                           # Runtime outputs (git-ignored)
│   ├── {optimizer}_metrics.json    # Per-optimizer training logs
│   ├── figures/                    # All saved plots
│   ├── trajectories/               # Parameter trajectory .npz files
│   ├── pca/                        # PCA model + projected trajectories
│   ├── contours/                   # Loss grid data + contour plots
│   └── advanced/                   # Sharpness, weight decay study outputs
│
├── run_experiment.py               # STEP 1 — Train and log
├── analyze.py                      # STEP 2 — Generate plots from logs
├── project_trajectories.py         # STEP 3 — PCA projection
├── reconstruct_landscape.py        # STEP 4 — Loss contour reconstruction
├── advanced_analysis.py            # STEP 5 — Sharpness + advanced studies
├── app.py                          # STEP 6 — Streamlit dashboard
│
├── RESEARCH_REPORT.md              # Publication-style research writeup
├── PHASE_PROMPTS.md                # Build prompts for all 11 phases
├── requirements.txt
└── README.md
```

---

## Installation

### 1. Clone and enter the project

```bash
git clone https://github.com/yourname/gradient-dynamics.git
cd gradient-dynamics
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### Requirements

```
torch
torchvision
numpy
matplotlib
scikit-learn
pyyaml
tqdm
plotly
streamlit
```

### 4. Verify installation

```bash
python -c "import torch; import numpy; import matplotlib; print('All good.')"
```

---

## Quick Start

Run the full pipeline in order. Each step depends on the previous one.

### Step 1 — Train models and log metrics

```bash
python run_experiment.py
```

Uses `configs/default.yaml` by default. To use a different config:

```bash
python run_experiment.py --config configs/cifar10_cnn.yaml
```

This trains each optimizer from **identical initialization** and logs:
- train/val loss per epoch
- validation accuracy per epoch
- gradient norms per epoch
- parameter trajectory snapshots

Outputs go to `logs/`.

---

### Step 2 — Generate analysis plots

```bash
python analyze.py
```

Generates from logs:
- Loss curves (train + val)
- Accuracy curves
- Gradient norm curves
- Per-layer gradient norm bar charts
- Benchmark comparison table
- Convergence speed chart

Outputs go to `logs/figures/`.

---

### Step 3 — Project optimizer trajectories via PCA

```bash
python project_trajectories.py
```

> Requires: `logs/trajectories/` must contain trajectory files from Step 1.

- Stacks all optimizer trajectories into a shared matrix
- Fits PCA on the combined data
- Projects each trajectory into 2D
- Plots trajectories in shared PCA space with directional arrows

Outputs go to `logs/pca/`.

---

### Step 4 — Reconstruct the loss landscape

```bash
python reconstruct_landscape.py
```

> Requires: `logs/pca/` must contain PCA results from Step 3.

This is the computationally expensive step. For each point on a 2D grid:
1. Reconstruct the full parameter vector using PCA directions
2. Load it into the model
3. Evaluate loss on the dataset
4. Record the value

Then plots a contour map with all optimizer paths overlaid.

Speed tip: set `grid_resolution: 20` in your config for faster results during development. Use `grid_resolution: 50` for final figures.

Outputs go to `logs/contours/`.

---

### Step 5 — Advanced analysis

```bash
python advanced_analysis.py
```

> Requires: completed experiment logs from Step 1.

Runs:
- Sharpness estimation (SAM-style) for each optimizer's final parameters
- Weight decay ablation study
- Learning rate schedule analysis

Outputs go to `logs/advanced/`.

---

### Step 6 — Launch the dashboard

```bash
streamlit run app.py
```

Opens an interactive browser dashboard with pages for:
- Running new experiments
- Exploring loss and accuracy curves
- Gradient analysis
- PCA trajectory viewer
- Loss landscape viewer
- Benchmark report

> Each page will show a "run this script first" message if its required data is missing.

---

## Configuration

All experiments are controlled by YAML config files.

### Full config reference

```yaml
dataset:
  name: mnist                    # mnist | fashion_mnist | cifar10 | svhn | cifar100
  data_dir: ./data
  val_split: 0.1                 # Fraction of training set used for validation

model:
  type: mlp                      # mlp | cnn | deep_mlp
  hidden_dims: [256, 128]        # MLP hidden layer sizes
  activation: relu               # relu | tanh | sigmoid | leaky_relu
  dropout: 0.0
  use_batchnorm: false           # deep_mlp only
  use_residual: false            # deep_mlp only

training:
  epochs: 20
  batch_size: 64
  learning_rate: 0.001
  seed: 42                       # Controls ALL randomness — model init, data order
  scheduler: null                # null | cosine | step | warmup_cosine

optimizers:
  - sgd
  - momentum
  - nesterov
  - adagrad
  - rmsprop
  - adam
  - adamw

logging:
  log_dir: ./logs
  save_params_every: 1           # Save trajectory snapshot every N epochs
  grid_range: 1.0                # Contour plot: range around optimum in PCA space
  grid_resolution: 30            # Contour plot: grid points per axis
```

---

## Supported Datasets

| Dataset | Difficulty | Input Shape | Classes | Notes |
|---|---|---|---|---|
| MNIST | Easy | 1×28×28 | 10 | Handwritten digits |
| Fashion-MNIST | Easy | 1×28×28 | 10 | Clothing items |
| CIFAR-10 | Medium | 3×32×32 | 10 | Natural images |
| SVHN | Medium | 3×32×32 | 10 | Street view house numbers |
| CIFAR-100 | Hard | 3×32×32 | 100 | Fine-grained natural images |

Harder datasets produce noisier gradients, sharper minima, and more interesting optimizer behavior. MNIST is ideal for development and debugging. CIFAR-10 and above are where optimizer differences become most visible.

---

## Supported Optimizers

| Name | Config key | Algorithm |
|---|---|---|
| SGD | `sgd` | Vanilla stochastic gradient descent |
| Momentum SGD | `momentum` | SGD with momentum=0.9 |
| Nesterov SGD | `nesterov` | SGD with Nesterov momentum=0.9 |
| AdaGrad | `adagrad` | Adaptive per-parameter learning rates |
| RMSProp | `rmsprop` | Running average of squared gradients |
| Adam | `adam` | Adaptive moment estimation |
| AdamW | `adamw` | Adam with decoupled weight decay |

**Scientific fairness guarantee:** Every optimizer is trained from the **exact same model initialization** and sees data in the **exact same order**. This is enforced by calling `set_seed(config['seed'])` before rebuilding the model for each optimizer. Without this, comparisons are meaningless.

---

## Supported Architectures

### MLP
Configurable depth and width. Good for MNIST. Fast to train.

```yaml
model:
  type: mlp
  hidden_dims: [256, 128]
  activation: relu
  dropout: 0.0
```

### CNN
Configurable convolutional layers. Required for CIFAR-10 and above.

```yaml
model:
  type: cnn
  in_channels: 1
  conv_layers:
    - {out_channels: 32, kernel_size: 3, stride: 1, padding: 1, pool: true}
    - {out_channels: 64, kernel_size: 3, stride: 1, padding: 1, pool: true}
  fc_dims: [128]
  activation: relu
  dropout: 0.25
```

### Deep MLP
Deep MLP with optional BatchNorm and residual connections. Good for studying vanishing gradients.

```yaml
model:
  type: deep_mlp
  hidden_dims: [512, 512, 256, 256, 128]
  activation: relu
  dropout: 0.2
  use_batchnorm: true
  use_residual: true
```

---

## Output Files Reference

After running the full pipeline, your `logs/` folder will contain:

```
logs/
├── sgd_metrics.json              # Full training log for SGD
├── adam_metrics.json             # Full training log for Adam
├── ...                           # One per optimizer
├── benchmark_report.json         # Full comparison data
├── benchmark_report.csv          # Summary table (pandas-readable)
│
├── figures/
│   ├── loss_curves.png
│   ├── accuracy_curves.png
│   ├── grad_norm_curves.png
│   ├── convergence_speed.png
│   └── gradient_stability.png
│
├── trajectories/
│   ├── sgd_trajectory.npz        # (epochs × num_params) parameter snapshots
│   ├── adam_trajectory.npz
│   └── ...
│
├── pca/
│   ├── pca_model.pkl             # Fitted sklearn PCA object
│   ├── projected_trajectories.npz
│   ├── pca_metadata.json         # Explained variance, optimizer names
│   ├── pca_trajectories.png      # Optimizer paths in 2D PCA space
│   └── explained_variance.png
│
├── contours/
│   ├── loss_grid.npz             # (alphas, betas, loss_grid)
│   ├── loss_contour_2d.png       # Flagship contour plot
│   └── loss_surface_3d.png       # 3D surface view
│
└── advanced/
    ├── sharpness_report.json
    ├── sharpness_comparison.png
    ├── weight_decay_study.json
    └── weight_decay_effect.png
```

---

## Research Questions This Framework Investigates

- **Why does Adam converge faster than SGD?**
  Visible in loss curves and convergence speed plots. Adam's adaptive per-parameter learning rates let it move efficiently along narrow valleys in the loss surface.

- **Why can SGD generalize better than Adam?**
  Visible in sharpness comparison plots. SGD's noisier updates bias it toward flatter minima, which generalize better (Keskar et al., 2017).

- **How do optimizer trajectories differ geometrically?**
  Visible in PCA trajectory plots. Adam typically takes more direct paths. SGD takes noisier, longer paths. These have measurable differences in path length and tortuosity.

- **How does dataset difficulty affect gradient stability?**
  Visible in gradient norm curves. Harder datasets produce higher variance gradient norms, especially for SGD.

- **What does a sharp minimum look like?**
  Visible in contour plots. Sharp minima appear as tight, high-curvature valleys. Flat minima appear as wide, low-curvature basins.

---

## Known Limitations

**PCA projection is a shadow, not the surface.**
A 2D contour plot is a projection of a space with potentially 100,000+ dimensions. The PCA directions capture maximum variance in the combined optimizer trajectories — they are not interpretable as individual weights. Every plot in this project includes this caveat.

**Contour reconstruction is slow.**
Evaluating loss at every grid point requires a forward pass per point. A 30×30 grid = 900 forward passes. Use `grid_resolution: 20` during development.

**Environment dependency.**
This project requires PyTorch. If running in a constrained environment (cloud notebooks, sandboxed terminals), verify that `torch`, `numpy`, `matplotlib`, and `streamlit` are all importable *in the same shell* before running any scripts.

**Phase dependency.**
Scripts must be run in order. If a page in the dashboard says data is missing, it will tell you exactly which script to run first.

---

## Build Phases

This project was built across 11 phases. `PHASE_PROMPTS.md` contains the full build prompt for each phase.

- [x] Phase 0 — Project Foundation
- [x] Phase 1 — Core Training Engine
- [x] Phase 2 — Gradient Diagnostics
- [x] Phase 3 — Multi-Optimizer Benchmarking
- [x] Phase 4 — Architecture Expansion
- [x] Phase 5 — Dataset Expansion
- [x] Phase 6 — Parameter Trajectory Logging
- [x] Phase 7 — PCA Projection
- [x] Phase 8 — Loss Contour Reconstruction
- [x] Phase 9 — Advanced Analysis
- [x] Phase 10 — Streamlit Dashboard
- [x] Phase 11 — Research Report & Documentation

---

## References

- Keskar et al. (2017). *On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima.* ICLR.
- Kingma & Ba (2015). *Adam: A Method for Stochastic Optimization.* ICLR.
- Li et al. (2018). *Visualizing the Loss Landscape of Neural Nets.* NeurIPS.
- Foret et al. (2021). *Sharpness-Aware Minimization for Efficiently Improving Generalization.* ICLR.
- Goodfellow, Bengio & Courville. *Deep Learning.* MIT Press, 2016.

---

## License

MIT License. Use freely for research and educational purposes.