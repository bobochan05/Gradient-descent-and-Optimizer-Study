# Results Interpretation Guide

## Loss Curves

Training loss measures how well the model fits the training set. Validation loss measures held-out performance.

Useful patterns:

- Training and validation loss both decrease: healthy optimization.
- Training loss decreases while validation loss increases: overfitting.
- Loss plateaus early: learning rate may be too low, gradients may vanish, or architecture capacity may be insufficient.
- Loss spikes: learning rate may be too high or gradients may be unstable.

Compare optimizers by both speed and final behavior. The fastest optimizer is not always the best generalizer.

## Accuracy Curves

Accuracy curves show task performance over epochs.

Useful patterns:

- Fast early rise: efficient initial optimization.
- Late crossover between optimizers: slower optimizers may find better regions.
- Large gap between training behavior and validation accuracy: possible sharp or overfit minimum.

Convergence speed is commonly measured as the first epoch reaching a target accuracy or the epoch of best validation accuracy.

## Gradient Norm Curves

The total gradient norm is

$$
\|g\|_2 = \sqrt{\sum_i \|g_i\|_2^2}.
$$

Interpretation:

- Very small sustained values below $10^{-4}$ suggest vanishing gradients.
- Very large values above $100$ suggest exploding gradients.
- Smooth decay suggests stable convergence.
- Repeated spikes suggest noisy or unstable optimization.

Adaptive optimizers may show different gradient norm profiles because they rescale updates internally.

## Per-Layer Gradient Norms

Per-layer bars show where learning signal is concentrated.

Useful patterns:

- Early layers near zero: possible vanishing gradient through depth.
- Final layers much larger than earlier layers: representation layers may be undertrained.
- Uniform moderate gradients: healthy signal propagation.
- Isolated spikes: unstable layer or poorly scaled component.

Batch normalization and residual connections often improve these profiles.

## PCA Trajectories

PCA trajectories show optimizer paths in the two directions of greatest parameter-trajectory variance.

Interpretation:

- Short direct path: optimizer moved efficiently in the projected space.
- Curved path: optimizer followed changing descent directions.
- Looping or oscillation: momentum, high learning rate, or noisy gradients may be influencing movement.
- Optimizers ending near each other: convergence to similar basin in projected space.
- Optimizers ending far apart: optimizer-dependent final regions.

PCA plots are projections. Movement outside the first two components is not shown.

## Loss Contours

Loss contours show a 2D slice through the high-dimensional loss surface.

Interpretation:

- Tight contour rings near an endpoint: sharper local region.
- Broad low-loss basin: flatter region.
- Trajectory crossing steep contours quickly: aggressive descent.
- Trajectory following a valley: optimizer is aligned with low-curvature structure.
- Multiple optimizers clustering in one basin: shared convergence region.

Contour plots are not the true full-dimensional surface. They are a diagnostic slice defined by PCA directions.

## Sharpness Values

Sharpness is estimated as

$$
S(\theta) = L(\theta+\epsilon) - L(\theta),
$$

where $\epsilon$ is a small perturbation in the gradient direction.

Interpretation:

- Higher sharpness: loss rises quickly near the solution.
- Lower sharpness: local neighborhood is flatter.
- Flatter minima are often associated with better generalization, though this is not guaranteed.

Sharpness should be compared only under identical $\rho$, data subset, architecture, and loss settings.

## Trajectory Geometry

Path length:

$$
\sum_t \|\theta_{t+1}-\theta_t\|_2.
$$

Displacement:

$$
\|\theta_T-\theta_0\|_2.
$$

Tortuosity:

$$
\tau = \frac{\text{path length}}{\text{displacement}}.
$$

High tortuosity indicates winding or indirect paths. Low tortuosity indicates a more direct route through parameter space.
