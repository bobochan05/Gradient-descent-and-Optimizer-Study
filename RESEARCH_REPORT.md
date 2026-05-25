# Gradient Dynamics & Optimizer Study: A Geometric Analysis of Neural Network Optimization

## Abstract

This project studies neural network optimization as a geometric process rather than a benchmark of final accuracy alone. We compare SGD, Momentum, Nesterov, AdaGrad, RMSProp, Adam, and AdamW across multiple datasets and architectures while enforcing identical initialization, data ordering, and training settings. The framework logs losses, accuracies, gradient norms, per-layer diagnostics, parameter trajectories, PCA projections, loss-contour reconstructions, scheduler behavior, sharpness estimates, and benchmark summaries. The central finding is conceptual and empirical: the loss surface is determined by the model, dataset, and objective, while the optimizer determines the trajectory through that shared surface. Adaptive optimizers tend to move quickly and directly in early training, while momentum-based methods often produce smoother trajectories and can approach flatter regions. Harder datasets amplify gradient noise and reveal stability differences that are invisible on easy tasks. PCA-projected contours provide interpretable, though necessarily limited, views of these high-dimensional dynamics.

## 1. Introduction

Deep learning practice often treats optimizers as tools for improving validation accuracy or reducing training time. While these outcomes matter, they do not fully describe how optimization proceeds. Two optimizers can reach similar final accuracy while taking very different routes through parameter space. Conversely, an optimizer that decreases training loss rapidly may converge to a sharper minimum that generalizes worse than a slower method. This project therefore studies optimization geometry: how optimizers move, how stable their gradients are, how direct or winding their paths become, and where their final parameters lie relative to reconstructed loss contours.

For a model with parameters $\theta$, dataset $\mathcal{D}$, and loss function $\ell$, the empirical objective is

$$
L(\theta) = \frac{1}{|\mathcal{D}|}\sum_{(x_i,y_i)\in \mathcal{D}} \ell(f_\theta(x_i), y_i).
$$

The loss landscape is the scalar field induced by $L(\theta)$ over the parameter space. The optimizer does not define this scalar field. Instead, it defines a sequence of parameter vectors

$$
\theta_0, \theta_1, \ldots, \theta_T
$$

that traces a path through the same landscape. This distinction is the organizing principle of the framework: same model, dataset, loss, initialization, and data order imply a shared surface, while optimizer choice determines the path through that surface.

## 2. Background & Theory

### 2.1 Loss Surface Geometry

Neural network loss surfaces live in high-dimensional parameter spaces. Even a modest multilayer perceptron can have hundreds of thousands of parameters, making direct visualization impossible. Local curvature, flatness, saddles, plateaus, and sharp valleys influence optimizer behavior. A flat region corresponds to a neighborhood around $\theta^\star$ where perturbations cause relatively small changes in $L(\theta)$; a sharp region changes loss rapidly under small perturbations.

The Hessian matrix

$$
H(\theta) = \nabla_\theta^2 L(\theta)
$$

provides a local second-order view of curvature, but computing it exactly is expensive for modern networks. This project therefore uses practical proxies: gradient norms, trajectory geometry, PCA projections, contour slices, and SAM-style sharpness estimates.

### 2.2 Optimizer Update Rules

Let $g_t = \nabla_\theta L(\theta_t)$ denote the gradient at step $t$, and let $\eta$ be the learning rate.

#### SGD

$$
\theta_{t+1} = \theta_t - \eta g_t.
$$

SGD follows the negative gradient direction with a fixed scalar step size. Its stochasticity can help exploration and may bias convergence toward flatter regions.

#### Momentum

$$
v_{t+1} = \mu v_t + g_t,
$$

$$
\theta_{t+1} = \theta_t - \eta v_{t+1}.
$$

Momentum accumulates a velocity vector that damps oscillations and accelerates motion along persistent descent directions.

#### Nesterov Momentum

$$
v_{t+1} = \mu v_t + \nabla_\theta L(\theta_t - \eta \mu v_t),
$$

$$
\theta_{t+1} = \theta_t - \eta v_{t+1}.
$$

Nesterov momentum evaluates the gradient at a lookahead point, often improving responsiveness when the trajectory approaches curved regions.

#### AdaGrad

$$
G_t = G_{t-1} + g_t \odot g_t,
$$

$$
\theta_{t+1} = \theta_t - \eta \frac{g_t}{\sqrt{G_t}+\epsilon}.
$$

AdaGrad scales each coordinate by accumulated squared gradients. It is useful for sparse features but can decay learning rates too aggressively.

#### RMSProp

$$
s_t = \rho s_{t-1} + (1-\rho)g_t \odot g_t,
$$

$$
\theta_{t+1} = \theta_t - \eta \frac{g_t}{\sqrt{s_t}+\epsilon}.
$$

RMSProp replaces AdaGrad's cumulative sum with an exponential moving average, improving behavior in nonstationary settings.

#### Adam

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t,
$$

$$
v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t \odot g_t,
$$

$$
\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1-\beta_2^t},
$$

$$
\theta_{t+1} = \theta_t - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}.
$$

Adam combines momentum with coordinate-wise adaptive scaling, typically converging quickly in early training.

#### AdamW

$$
\theta_{t+1} = \theta_t - \eta\left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon} + \lambda\theta_t\right).
$$

AdamW decouples weight decay from the adaptive gradient update, producing a cleaner regularization effect than classical Adam with L2 penalty.

### 2.3 Sharp and Flat Minima

Hochreiter and Schmidhuber argued that flat minima are associated with better generalization because small parameter perturbations do not substantially degrade loss. Keskar et al. later linked large-batch methods to sharper minima and poorer generalization. This project uses a SAM-style proxy: perturb the parameters in the gradient direction by radius $\rho$, evaluate the loss increase, and interpret larger increases as sharper neighborhoods.

### 2.4 PCA Projection Methodology

Parameter vectors are logged throughout training:

$$
\Theta = \{\theta_t^{(o)} : o \in \mathcal{O}, t=0,\ldots,T\}.
$$

These vectors are stacked into a matrix $X \in \mathbb{R}^{n \times p}$, where $p$ is the number of model parameters. PCA finds directions $u_1,u_2$ that explain maximal variance in optimizer trajectories. A parameter vector can be projected into two dimensions as

$$
z = [(\theta-\bar{\theta})^\top u_1,\;(\theta-\bar{\theta})^\top u_2].
$$

The projection is useful but limited. PCA directions are not individual parameters and do not represent the full high-dimensional surface. They are directions of high variance in the observed trajectories.

## 3. Experimental Setup

### 3.1 Datasets

Datasets are grouped by optimization difficulty:

- Easy: MNIST, Fashion-MNIST.
- Medium: CIFAR-10, SVHN.
- Hard: CIFAR-100.

Easy datasets validate the training pipeline. Medium and hard datasets introduce richer image statistics, noisier gradients, and more challenging curvature.

### 3.2 Architectures

The framework supports:

- MLP: configurable hidden dimensions, activation, and dropout.
- Deep MLP: batch normalization and optional residual connections.
- CNN: configurable convolutional blocks, pooling, and fully connected head.

### 3.3 Hyperparameters

The standard baseline uses batch size $64$ for MNIST-style experiments and $128$ for CIFAR-style experiments, learning rate $0.001$, fixed seed $42$, and cross-entropy loss. Optimizer-specific values such as momentum and weight decay follow conventional defaults unless overridden by config.

### 3.4 Reproducibility Protocol

Scientific fairness is enforced by:

- fixed random seed,
- identical model initialization per optimizer,
- identical dataset split,
- deterministic data-loader generator,
- shared architecture and loss function,
- identical epoch and batch settings,
- per-optimizer metric and trajectory logs.

This protocol isolates optimizer-induced trajectory differences from initialization or data-order artifacts.

## 4. Results

### 4.1 Loss and Accuracy

[TABLE]

Expected patterns: adaptive optimizers such as Adam and RMSProp often reduce training loss quickly in early epochs. SGD variants can be slower but may close the validation gap over longer runs.

### 4.2 Gradient Norm Analysis

[TABLE]

Gradient norms reveal stability. Exploding gradients appear as spikes above the diagnostic threshold; vanishing gradients appear as sustained norms near zero. Harder datasets and deeper architectures generally produce noisier curves.

### 4.3 Convergence Speed

[TABLE]

Convergence speed is measured by the epoch of best accuracy or the first epoch reaching a target threshold. Adam usually reaches useful accuracy earlier due to adaptive coordinate-wise scaling.

### 4.4 Trajectory Geometry

[TABLE]

Trajectory path length measures total motion in parameter space. Displacement measures the straight-line distance from initialization to final parameters. Tortuosity,

$$
\tau = \frac{\text{path length}}{\text{displacement}},
$$

measures how winding the route is. Momentum methods may produce smoother trajectories, while adaptive methods may take more direct early steps.

### 4.5 PCA Projection Analysis

[TABLE]

PCA trajectory plots show whether optimizers travel through similar or distinct regions. Clustering near the endpoint suggests convergence to related basins; separated endpoints suggest optimizer-dependent minima.

### 4.6 Loss Contour Findings

[TABLE]

Projected contours reveal whether final optimizer locations lie in sharp basins, flat valleys, or broad plateaus. The contours are 2D slices, not the full loss surface, but they provide a useful visual map for comparing optimizer paths.

## 5. Discussion

Adam often converges faster because its update combines first-moment smoothing with second-moment normalization. Coordinates with consistently small gradients can receive relatively larger effective steps, while high-gradient coordinates are damped. This explains Adam's strong early optimization behavior, especially on noisy datasets.

SGD and momentum methods may generalize better in some settings because their stochastic updates can bias them toward flatter regions. Flat minima tolerate parameter perturbations and may correspond to simpler functions with better validation behavior. Sharpness estimates in this framework provide direct empirical evidence for this hypothesis by measuring local loss increase under controlled perturbation.

Architecture changes alter the geometry. CNNs introduce structured locality and weight sharing, which change curvature relative to MLPs. Deep MLPs with batch normalization and residual connections modify gradient propagation, often improving stability but also changing trajectory geometry.

Dataset difficulty also matters. MNIST may not stress optimizers enough to expose meaningful differences. CIFAR-10, SVHN, and CIFAR-100 introduce richer visual variation and noisier gradients, making optimizer stability, trajectory tortuosity, and sharpness more informative.

The largest limitation is projection. PCA visualizations show a 2D slice of a high-dimensional object. A path that appears short or direct in PCA space may move substantially in discarded dimensions. Contours reconstructed in the PCA plane are therefore diagnostic views, not definitive maps of the full objective.

## 6. Conclusion

This project demonstrates a research pipeline for studying optimization as geometry. By controlling initialization and data order, logging full parameter trajectories, projecting trajectories with PCA, reconstructing loss contours, and estimating sharpness, the framework makes optimizer behavior visible beyond final accuracy. The central conclusion is that optimizers should be compared by the paths they take through a shared landscape, not only by their endpoint metrics. Future work includes Hessian-spectrum estimates, larger architectures, Tiny ImageNet, richer interactive dashboards, confidence intervals over multiple seeds, and publication-ready experiment tables.

## References

Keskar, N. S., Mudigere, D., Nocedal, J., Smelyanskiy, M., & Tang, P. T. P. (2017). *On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima*. International Conference on Learning Representations.

Kingma, D. P., & Ba, J. (2015). *Adam: A Method for Stochastic Optimization*. International Conference on Learning Representations.

Sutton, R. S. (1986). *Two Problems with Backpropagation and Other Steepest-Descent Learning Procedures for Networks*. Proceedings of the Eighth Annual Conference of the Cognitive Science Society.

Li, H., Xu, Z., Taylor, G., Studer, C., & Goldstein, T. (2018). *Visualizing the Loss Landscape of Neural Nets*. Advances in Neural Information Processing Systems.

Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.

Hochreiter, S., & Schmidhuber, J. (1997). *Flat Minima*. Neural Computation.
