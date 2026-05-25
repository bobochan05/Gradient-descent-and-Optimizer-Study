# Optimizer Guide

## SGD

Update rule:

$$
\theta_{t+1} = \theta_t - \eta g_t.
$$

Intuition: move directly opposite the current gradient.

Strengths:

- simple and stable,
- strong generalization in many vision tasks,
- useful baseline for optimizer geometry.

Weaknesses:

- sensitive to learning rate,
- slow in ravines or poorly conditioned landscapes,
- can oscillate without momentum.

Recommended use cases:

- controlled baselines,
- long training schedules,
- studies of flat minima and generalization.

Expected landscape behavior:

SGD often follows noisy but simple paths. It may move more slowly but can settle in broad regions.

## Momentum

Update rule:

$$
v_{t+1} = \mu v_t + g_t,
$$

$$
\theta_{t+1} = \theta_t - \eta v_{t+1}.
$$

Intuition: accumulate velocity so persistent descent directions are amplified.

Strengths:

- faster than plain SGD,
- reduces oscillation,
- effective in curved valleys.

Weaknesses:

- momentum coefficient requires tuning,
- can overshoot minima,
- may carry stale direction in rapidly changing regions.

Recommended use cases:

- CNN training,
- medium and hard datasets,
- comparisons of smooth versus direct trajectories.

Expected landscape behavior:

Momentum usually produces smoother, longer arcs and can traverse valleys more efficiently than SGD.

## Nesterov Momentum

Update rule:

$$
v_{t+1} = \mu v_t + \nabla L(\theta_t - \eta\mu v_t),
$$

$$
\theta_{t+1} = \theta_t - \eta v_{t+1}.
$$

Intuition: look ahead along the velocity direction before computing the correction.

Strengths:

- often more responsive than classical momentum,
- can reduce overshooting,
- useful in curved optimization paths.

Weaknesses:

- still sensitive to learning rate and momentum,
- more complex interpretation than SGD,
- benefits can be task-dependent.

Recommended use cases:

- comparisons against Momentum,
- studying lookahead behavior in PCA trajectories.

Expected landscape behavior:

Nesterov trajectories may appear smoother and slightly more anticipatory near bends in the surface.

## AdaGrad

Update rule:

$$
G_t = G_{t-1} + g_t \odot g_t,
$$

$$
\theta_{t+1} = \theta_t - \eta \frac{g_t}{\sqrt{G_t}+\epsilon}.
$$

Intuition: reduce step size for parameters that have received large gradients.

Strengths:

- strong for sparse features,
- coordinate-wise adaptation,
- little manual scheduling needed early on.

Weaknesses:

- accumulated denominator grows monotonically,
- learning can become too slow,
- less common for modern CNN training.

Recommended use cases:

- sparse data,
- studying adaptive-coordinate effects.

Expected landscape behavior:

AdaGrad may move quickly early and then slow dramatically as accumulated squared gradients grow.

## RMSProp

Update rule:

$$
s_t = \rho s_{t-1} + (1-\rho)g_t \odot g_t,
$$

$$
\theta_{t+1} = \theta_t - \eta \frac{g_t}{\sqrt{s_t}+\epsilon}.
$$

Intuition: normalize gradients by a moving average of recent squared gradients.

Strengths:

- handles nonstationary curvature,
- avoids AdaGrad's permanently shrinking rates,
- works well with noisy gradients.

Weaknesses:

- more hyperparameters,
- can converge to sharper minima,
- less theoretically transparent than SGD.

Recommended use cases:

- noisy datasets,
- recurrent or nonstationary optimization,
- adaptive optimizer comparisons.

Expected landscape behavior:

RMSProp can make direct adaptive moves and may show stable but optimizer-specific paths.

## Adam

Update rule:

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

Intuition: combine momentum with adaptive per-parameter learning rates.

Strengths:

- fast early convergence,
- robust default behavior,
- handles noisy and sparse gradients.

Weaknesses:

- can generalize worse than SGD in some settings,
- effective step sizes can be difficult to interpret,
- may converge to sharper minima.

Recommended use cases:

- fast experimentation,
- difficult datasets,
- baseline adaptive optimizer.

Expected landscape behavior:

Adam often takes efficient early paths and may cluster separately from SGD-like optimizers.

## AdamW

Update rule:

$$
\theta_{t+1} = \theta_t - \eta\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon} - \eta\lambda\theta_t.
$$

Intuition: Adam with decoupled weight decay.

Strengths:

- better regularization behavior than Adam with coupled L2 penalty,
- strong modern default,
- useful for larger models.

Weaknesses:

- weight decay requires tuning,
- still inherits Adam's adaptive-step complexity,
- can be sensitive to schedule.

Recommended use cases:

- CNNs,
- regularized training,
- weight decay studies.

Expected landscape behavior:

AdamW may follow Adam-like adaptive paths while ending in less overfit or smoother regions depending on decay strength.
