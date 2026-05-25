# Methodology

This document describes the technical design of Gradient Dynamics & Optimizer Study.

## 1. Training Pipeline Architecture

```text
Config YAML
    |
    v
Dataset registry and loader
    |
    v
Model factory
    |
    v
Optimizer factory
    |
    v
Training engine
    |
    +--> MetricLogger
    |       - train loss
    |       - validation loss
    |       - accuracy
    |       - gradient norms
    |       - learning rate
    |
    +--> TrajectoryLogger
    |       - epoch indices
    |       - flattened parameter vectors
    |
    +--> BenchmarkRunner
            - comparison table
            - JSON report
            - CSV report
```

Each optimizer is trained from an identical initialization with identical data ordering. This makes the optimizer the experimental variable of interest.

## 2. Gradient Norm Computation

For parameters $\theta = \{\theta_1,\ldots,\theta_k\}$ and gradients $g_i = \nabla_{\theta_i} L$, the total gradient norm is

$$
\|g\|_2 = \sqrt{\sum_{i=1}^{k} \|g_i\|_2^2}.
$$

The implementation iterates over `model.parameters()`, skips parameters without gradients, computes each parameter's L2 norm, squares it, sums the squares, and takes the square root.

Per-layer gradient norms are computed for named parameters:

$$
\text{layer\_norm}_j = \|\nabla_{\theta_j}L\|_2.
$$

These diagnostics identify unstable optimization, vanishing gradients, exploding gradients, and uneven layer-wise learning.

## 3. Parameter Trajectory Logging

Optimizer trajectories are recorded by flattening model parameters into a vector:

$$
\theta_t = \operatorname{concat}(\theta_t^{(1)}, \theta_t^{(2)}, \ldots, \theta_t^{(k)}).
$$

At configured epochs, the framework stores:

- epoch index,
- flattened parameter vector,
- optimizer name,
- save interval.

The saved `.npz` trajectory archive contains:

```text
optimizer_name
save_every
epochs
trajectory
```

where `trajectory` has shape `(num_snapshots, num_parameters)`.

Trajectory logging matters because scalar metrics cannot reveal how an optimizer moved. Two optimizers may reach similar loss values while following very different paths through parameter space.

## 4. PCA Projection Methodology

Let all optimizer snapshots be stacked into matrix

$$
X \in \mathbb{R}^{n \times p},
$$

where $n$ is the number of saved snapshots and $p$ is the parameter count. PCA centers this matrix:

$$
\tilde{X} = X - \bar{X},
$$

then finds directions $u_1,u_2,\ldots$ maximizing projected variance.

The 2D projection of a parameter vector is

$$
z(\theta) =
\begin{bmatrix}
(\theta-\bar{\theta})^\top u_1 \\
(\theta-\bar{\theta})^\top u_2
\end{bmatrix}.
$$

Step-by-step:

1. Load all optimizer trajectory files.
2. Stack all parameter vectors.
3. Fit PCA on the stacked matrix.
4. Transform each optimizer trajectory into 2D.
5. Save projected trajectories and explained variance metadata.

The PCA axes are trajectory-variance directions, not interpretable individual weights.

## 5. Loss Contour Reconstruction

The reconstructed contour is a 2D slice through high-dimensional parameter space. Let $\theta_c$ be the center parameter vector, usually the final vector from the best optimizer. Let $u_1$ and $u_2$ be the first two PCA directions.

Grid points are reconstructed by

$$
\theta(\alpha,\beta) = \theta_c + \alpha u_1 + \beta u_2.
$$

For each grid point:

1. Construct $\theta(\alpha,\beta)$.
2. Load it into the model using `unflatten_parameters`.
3. Evaluate validation loss on a limited number of batches.
4. Restore original model parameters.
5. Store the loss in a 2D grid.

The result is a contour surface:

$$
Z_{ij} = L(\theta(\alpha_i,\beta_j)).
$$

Optimizer trajectories are overlaid after projecting them into the same centered PCA plane.

## 6. Sharpness Estimation

The framework uses a SAM-style sharpness proxy. First compute the gradient direction at the final parameters:

$$
g = \nabla_\theta L(\theta).
$$

Then perturb parameters by radius $\rho$:

$$
\epsilon = \rho \frac{g}{\|g\|_2}.
$$

Sharpness is estimated as

$$
S(\theta) = L(\theta+\epsilon) - L(\theta).
$$

Higher values indicate that small perturbations increase loss strongly, suggesting a sharper local region. Lower values suggest flatter minima.

The implementation restores original parameters after every estimate.

## 7. Scientific Limitations and Caveats

PCA projections are lossy. A 2D contour is not the complete high-dimensional loss landscape.

Trajectory path length depends on snapshot frequency. More frequent logging can increase measured path length.

Sharpness estimates depend on $\rho$, batch subset, and loss scale. They should be compared under identical settings.

Single-seed experiments are useful for debugging geometry, but publication-level conclusions require multiple seeds and confidence intervals.

Validation accuracy alone does not prove generalization behavior. It should be interpreted with loss curves, gradient diagnostics, sharpness, and trajectory geometry.
