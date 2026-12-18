---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.18.1
kernelspec:
  display_name: venv
  language: python
  name: python3
---

# How to use prfmodel models with your own estimation code

+++

**Author**: Blazej M. Baczkowski (b.baczkowski@esciencecenter.nl)

**Difficulty**: Advanced

+++

prfmodel comes with its own fitters (grid search, least squares, and stochastic gradient descent). Sometimes you need
something they don't offer, for example a different optimization algorithm, a different measure of fit, or an estimate
of how uncertain the fitted parameters are. In that case, you can use the model's predictions in your own estimation
code. This tutorial shows how.

Fitting a model means searching for the parameter values whose prediction best matches the data. The mismatch is
measured by a single number, the **loss** (e.g., the sum of squared differences between prediction and data). Most
search methods need to know, at the current parameter values, in which direction to change each parameter to reduce
the loss, and how strongly the loss reacts to each change. This information is called the **gradient** of the loss:
one number per parameter.

You don't have to derive the gradient by hand. The Keras backend that prfmodel runs on (TensorFlow, JAX, or PyTorch)
computes it automatically. It records every operation from the parameters to the loss and then works backwards
through them. This only works if all of these operations happen in the backend's own arrays, which are called
**tensors**. Calling a model directly, as in `model(stimulus, parameters)`, converts the prediction into a NumPy array,
and the backend loses track of how the prediction depends on the parameters. The model's `call` method instead takes
the parameters as tensors and returns the prediction as a tensor, so the backend can compute the gradient. In Part 1,
we will see both ways side by side.

We will use one model and one simulated voxel for three tasks:

1. **Fitting with an external optimizer**: minimize the loss with {py:func}`scipy.optimize.minimize`, using gradients
   computed by the backend.
2. **Approximate uncertainty**: estimate standard errors of the parameters from the curvature of the loss at the
   optimum (a Laplace approximation).
3. **Sampling the posterior**: write a small Hamiltonian Monte Carlo (HMC) sampler to draw samples from the posterior
   distribution of the parameters. This shows what libraries such as numpyro, blackjax, or tensorflow-probability do
   internally.

+++

In this tutorial, we use the TensorFlow backend. Only the parts that compute gradients are specific to TensorFlow;
with the JAX or PyTorch backend, you would use `jax.grad` or `torch.autograd` instead.

```{code-cell} ipython3
import os
from importlib.util import find_spec

import pandas as pd

# Set keras backend to 'tensorflow' (this is normally the default)
os.environ["KERAS_BACKEND"] = "tensorflow"
# Print parameter DataFrames with three decimals
pd.set_option("display.precision", 3)

if find_spec("tensorflow") is None:
    msg = 'Could not find the tensorflow package. Please install it with: pip install "prfmodel[tensorflow]"'
    raise ImportError(msg)
```

## Simulating data

We load the example bar stimulus that is included in the package and simulate the response of a single voxel with a
Gaussian 2D pRF model. To make the uncertainty estimates in the later sections meaningful, we add Gaussian noise to the
simulated response.

```{code-cell} ipython3
import numpy as np
from prfmodel.examples import load_2d_prf_bar_stimulus
from prfmodel.models.prf import Gaussian2DPRFModel

stimulus = load_2d_prf_bar_stimulus()
model = Gaussian2DPRFModel()

true_params = pd.DataFrame(
    {
        "mu_x": [-2.1],
        "mu_y": [1.45],
        "sigma": [1.35],
        # delay, dispersion, undershoot, u_dispersion, and ratio use the default Glover HRF parameters
        "weight_deriv": [-0.5],
        "baseline": [10.0],
        "amplitude": [1.1],
    },
)

clean_response = model(stimulus, true_params)[0]

rng = np.random.default_rng(0)
noise_sd = 0.3 * clean_response.std()
observed = clean_response + rng.normal(scale=noise_sd, size=clean_response.shape)
```

```{code-cell} ipython3
import matplotlib.pyplot as plt

plt.plot(observed, ".", color="gray", label="Observed (noisy)")
plt.plot(clean_response, label="True response")
plt.xlabel("Frame")
plt.legend();
```

## Finding starting values

Like the built-in fitters, gradient-based methods only find the nearest optimum. So we first locate the pRF with a
quick grid search and least squares, as in the other tutorials. Your own estimation code can be combined freely with
the prfmodel fitters.

```{code-cell} ipython3
from prfmodel.fitters import GridFitter
from prfmodel.fitters import LeastSquaresFitter
from prfmodel.fitters import grid_values_2d_prf

grid_values = grid_values_2d_prf(
    stimulus,
    num_mu=11,
    mu_extent=1.0,  # Centers span the stimulus
    num_sigma=10,
    sigma_range=(0.5, 3.0),
    log_sigma=False,
) | {
    "weight_deriv": [-0.5],
    "baseline": [0.0],
    "amplitude": [1.0],
}

grid_fitter = GridFitter(model=model, stimulus=stimulus, compile_step=True)
_, grid_params = grid_fitter.fit(data=observed[None], parameter_values=grid_values, batch_size=20)

ls_fitter = LeastSquaresFitter(model=model, stimulus=stimulus)
_, init_params = ls_fitter.fit(
    data=observed[None],
    parameters=grid_params,
    slope_name="amplitude",
    intercept_name="baseline",
)

init_params
```

## Part 1: Fitting with SciPy

### The simple way

{py:func}`scipy.optimize.minimize` searches for the parameter values that minimize a function. It knows nothing about
pRF models or data frames: it works with a plain vector of numbers, which by convention is called `theta`. So we write
a function that takes such a vector, puts the values into a data frame, predicts the response with the model, and
returns the loss (the sum of squared differences between prediction and data).

We estimate five parameters and keep `weight_deriv` fixed. The list `free_names` sets the order of the parameters in
`theta`: `theta[0]` is `mu_x`, `theta[1]` is `mu_y`, and so on.

```{code-cell} ipython3
free_names = ["mu_x", "mu_y", "sigma", "baseline", "amplitude"]
fixed_params = {"weight_deriv": [-0.5]}


def loss_numpy(theta):
    """Sum of squared differences between the prediction for `theta` and the observed response."""
    params = pd.DataFrame([theta], columns=free_names).assign(**fixed_params)
    prediction = model(stimulus, params, dtype="float64")[0]
    return np.sum((prediction - observed) ** 2)
```

We start the search from the grid search estimates. We use the L-BFGS-B algorithm, which lets us keep `sigma` positive
with a bound.

```{code-cell} ipython3
import time

from scipy.optimize import minimize

theta_init = init_params[free_names].to_numpy()[0]
bounds = [(None, None), (None, None), (1e-3, None), (None, None), (None, None)]

start_time = time.perf_counter()
result_numpy = minimize(loss_numpy, theta_init, method="L-BFGS-B", bounds=bounds)
time_numpy = time.perf_counter() - start_time

print(result_numpy.message)
print(f"Iterations: {result_numpy.nit}, calls of loss_numpy: {result_numpy.nfev}, time: {time_numpy:.2f} s")
```

This works. To see what happened, it helps to know how L-BFGS-B searches. At each iteration, it uses the gradient of
the loss to decide in which direction to change the parameters. But our function only returns the loss, and SciPy
cannot look inside it to work out the gradient. So SciPy estimates the gradient by trial and error: it calls the
function once at the current `theta`, and then once more for each parameter, with that parameter changed by a tiny
amount, to see how the loss reacts. With five parameters, that is six model runs for every gradient, which is why the
number of calls is several times the number of iterations. The estimated gradient is also only approximately right,
because the change cannot be made infinitely small.

### Exact gradients from the backend

The backend (here, TensorFlow) can compute the exact gradient, in a single pass, together with the loss. As explained
in the introduction, this only works if the whole computation from `theta` to the loss happens in tensors. So we
rewrite `loss_numpy` with tensors. It is the same function, with three replacements:

- the `pandas.DataFrame` becomes a {py:class}`~prfmodel.utils.TensorFrame`, its tensor counterpart,
- `model(...)` becomes `model.call(...)`, which takes and returns tensors,
- the NumPy functions become their {py:mod}`keras.ops` equivalents.

`model.call` also expects the stimulus and the data as tensors, so we convert them once beforehand.

```{code-cell} ipython3
from keras import ops
from prfmodel.utils import TensorFrame

DTYPE = "float64"

stimulus_tensors = stimulus.to_tensors(DTYPE)
observed_tensor = ops.convert_to_tensor(observed, dtype=DTYPE)


def predict(theta):
    """Predict the response for `theta`, as a tensor."""
    params = {name: theta[i] for i, name in enumerate(free_names)} | fixed_params
    return model.call(stimulus_tensors, TensorFrame(params, dtype=DTYPE))[0]


def loss(theta):
    """Sum of squared differences between the prediction for `theta` and the observed response, as a tensor."""
    return ops.sum(ops.square(predict(theta) - observed_tensor))
```

Now TensorFlow can compute the gradient. A `tf.GradientTape` records the operations inside its `with` block, and
`tape.gradient(value, theta)` then returns the gradient of `value` with respect to `theta`: one number per parameter.
The decorator `@tf.function` compiles the function, which makes repeated calls much faster.

```{code-cell} ipython3
import tensorflow as tf


@tf.function(input_signature=[tf.TensorSpec(shape=[len(free_names)], dtype=tf.float64)])
def loss_and_grad_tf(theta):
    with tf.GradientTape() as tape:
        tape.watch(theta)
        value = loss(theta)
    return value, tape.gradient(value, theta)
```

SciPy still works with NumPy, so we add a small function that converts SciPy's `theta` into a tensor and the loss and
gradient back into NumPy. Then we run the same L-BFGS-B search as before. The only difference is `jac=True`, which tells
SciPy that our function returns the gradient along with the loss, so SciPy no longer has to estimate it.

```{code-cell} ipython3
def loss_and_grad(theta):
    """Loss and gradient for `theta`, as NumPy values."""
    value, grad = loss_and_grad_tf(tf.constant(theta, dtype=tf.float64))
    return float(value), grad.numpy()


# Call once before timing, because TensorFlow compiles the function on its first call
loss_and_grad(theta_init)

start_time = time.perf_counter()
result = minimize(loss_and_grad, theta_init, jac=True, method="L-BFGS-B", bounds=bounds)
time_grad = time.perf_counter() - start_time
theta_hat = result.x

print(result.message)
print(f"Iterations: {result.nit}, calls of loss_and_grad: {result.nfev}, time: {time_grad:.2f} s")
```

The search takes about as many iterations as before, but now each iteration needs only one call instead of six. A call
of `loss_and_grad` does more work than a single model run, because computing the gradient takes an extra pass back
through the computation. Even so, it is much cheaper than six model runs, which is why the fit is faster overall. (Part
of the speed-up also comes from compiling with `tf.function`; the number of calls shows the effect of the gradient
alone.) The
advantage grows with the number of parameters: estimating the gradient by trial and error costs one extra model run per
parameter, while the cost of the exact gradient hardly depends on the number of parameters.

Both fits arrive at practically the same estimates, which are close to the true values; the remaining differences are
due to the noise.

```{code-cell} ipython3
pd.DataFrame(
    [true_params[free_names].to_numpy()[0], theta_init, result_numpy.x, theta_hat],
    index=["true", "start", "scipy (estimated gradient)", "scipy (exact gradient)"],
    columns=free_names,
)
```

Because you write the loss yourself, you are not limited to the squared error. For example, you could use a robust loss
that downweights frames with artifacts, add a penalty term, or fit several voxels with shared parameters. As long as
the loss is computed with {py:mod}`keras.ops` from the output of `call`, the backend computes its gradient.

```{code-cell} ipython3
from prfmodel.plotting import plot_observed_predicted

scipy_params = pd.DataFrame([theta_hat], columns=free_names).assign(**fixed_params)

plot_observed_predicted(observed, {"Predicted (scipy)": model(stimulus, scipy_params)[0]}, observed_label="Observed");
```

## Part 2: Approximate uncertainty from the curvature of the loss

A point estimate does not tell us how precisely the data determine each parameter. If the noise is Gaussian, a
classic approximation (the Laplace approximation) uses the curvature of the loss at the optimum: where the loss rises
steeply, the parameter is well determined; where it is flat, it is uncertain.

The curvature is described by the **Hessian**: the second derivatives of the loss. A second derivative is the
derivative of a derivative, just as acceleration is the rate of change of speed, which is in turn the rate of change of
position. Here, the loss plays the role of position, the gradient the role of speed (how fast the loss changes with
each parameter), and the Hessian the role of acceleration (how fast each element of the gradient changes with each
parameter). With five parameters, the gradient has five numbers and the Hessian is a $5 \times 5$ matrix.

So we need to differentiate twice, and we use one gradient tape for each round:

- The **inner tape** records the computation of the loss. `inner_tape.gradient` works backwards through this record and
  returns the gradient, as in Part 1.
- The **outer tape** surrounds all of this. Note the indentation: the line `grad = ...` is outside the inner tape's
  block but inside the outer one. So the outer tape records not only the loss computation, but also how the gradient
  was computed from it. That lets it differentiate the gradient.
- `outer_tape.jacobian(grad, ...)` differentiates each of the five gradient elements with respect to the five
  parameters, which gives the Hessian. We use `jacobian` instead of `gradient` because `grad` is a vector, not a single
  number. Because `jacobian` goes back through the outer tape's record once for each gradient element, we create the
  outer tape with `persistent=True`; a normal tape discards its record after one use.

```{code-cell} ipython3
theta_hat_tensor = tf.constant(theta_hat, dtype=tf.float64)

with tf.GradientTape(persistent=True) as outer_tape:
    outer_tape.watch(theta_hat_tensor)
    with tf.GradientTape() as inner_tape:
        inner_tape.watch(theta_hat_tensor)
        value = loss(theta_hat_tensor)
    grad = inner_tape.gradient(value, theta_hat_tensor)  # First round: the gradient

hessian = outer_tape.jacobian(grad, theta_hat_tensor, experimental_use_pfor=False).numpy()  # Second round

pd.DataFrame(hessian, index=free_names, columns=free_names)
```

From the Hessian, we get the approximate uncertainty of the estimates. With noise variance $s^2$, the approximate
covariance matrix of the estimates is

$$\Sigma \approx 2 s^2 H^{-1},$$

where $H$ is the Hessian of the sum of squared differences. Inverting the Hessian turns "steep" into "small": a strongly
curved loss gives a small variance. We estimate $s^2$ from the residuals of the fit, and the standard errors are the
square roots of the diagonal of $\Sigma$.

```{code-cell} ipython3
num_frames = len(observed)
noise_var = result.fun / (num_frames - len(free_names))
covariance = 2.0 * noise_var * np.linalg.inv(hessian)
std_errors = np.sqrt(np.diag(covariance))

pd.DataFrame(
    {"true": true_params[free_names].to_numpy()[0], "estimate": theta_hat, "std. error": std_errors},
    index=free_names,
)
```

The standard errors tell us how far the estimates are likely to be from the true values. The true values should
typically lie within about two standard errors of the estimates.

The Laplace approximation is cheap, but it assumes that the uncertainty has the shape of a Gaussian centered on the
estimate. To check this assumption, or when it does not hold, we can draw samples from the posterior distribution
instead.

+++

## Part 3: Sampling the posterior with Hamiltonian Monte Carlo

Bayesian estimation describes the uncertainty about the parameters as a probability distribution, the posterior.
Instead of computing the posterior directly, samplers draw many parameter values from it. Their spread then shows the
uncertainty.

Hamiltonian Monte Carlo (HMC) is the sampler used by most modern Bayesian libraries. It treats the negative log
posterior as a landscape and simulates a ball rolling over it: the gradient tells the ball which way is downhill, so it
moves efficiently to plausible parameter values. A random push (the "momentum") at each iteration makes sure that the
ball explores the whole distribution instead of only rolling to the bottom.

```{admonition} For illustration only
:class: warning

The sampler below is deliberately minimal, to show how gradients are used. For real analyses, use a well-tested
library such as [numpyro](https://num.pyro.ai), [blackjax](https://blackjax-devs.github.io/blackjax/), or
[tensorflow-probability](https://www.tensorflow.org/probability). They adapt the sampler settings automatically, run
several chains, and provide diagnostics that tell you whether the samples can be trusted.
```

+++

We assume flat priors (all parameter values are equally plausible a priori, except that `sigma` must be positive) and
Gaussian noise with the variance estimated above. The negative log posterior is then the loss divided by $2 s^2$.

To move the ball, the sampler needs the slope of this landscape at the ball's position, that is, the gradient. It
needs it at every step of the simulation, about ten thousand times in total. So, like SciPy in Part 1, the sampler
works with NumPy arrays, and gets the loss and its exact gradient from `loss_and_grad`, which uses `model.call` and
tensors inside. Exact gradients matter even more here than in Part 1. Estimating them by trial and error would cost
six model runs each time. Worse, the estimates would be slightly wrong, which makes the simulated path of the ball
inaccurate, so that the sampler would reject more of its proposals (see the acceptance step below).

The parameters have very different scales (e.g., `baseline` is around 10 and `sigma` around 1), which makes it hard
to choose one step size for the sampler. We avoid this by sampling in rescaled coordinates `z`, using the Laplace
covariance from Part 2: $\theta = \hat\theta + L z$, where $L$ is the Cholesky factor of $\Sigma$. In these
coordinates, the posterior is roughly a standard normal distribution.

```{code-cell} ipython3
chol = np.linalg.cholesky(covariance)


def neg_log_posterior_and_grad(z):
    """Negative log posterior and its gradient in the rescaled coordinates `z`."""
    theta = theta_hat + chol @ z
    if theta[free_names.index("sigma")] <= 0:  # Outside the prior: zero posterior probability
        return np.inf, None
    value, grad_theta = loss_and_grad(theta)
    # Chain rule: d/dz = L^T d/dtheta
    return value / (2.0 * noise_var), chol.T @ grad_theta / (2.0 * noise_var)
```

Each HMC iteration draws a random momentum, simulates the rolling ball for a number of small steps (the "leapfrog"
integrator), and then accepts or rejects the end point. The acceptance step corrects for the small errors of the
simulation, so that the samples come from the exact posterior.

```{code-cell} ipython3
def hmc(neg_log_post_and_grad, z_init, num_samples, num_burn_in, step_size, num_steps, rng):
    z = z_init
    energy, grad = neg_log_post_and_grad(z)
    samples = []
    num_accepted = 0

    for i in range(num_burn_in + num_samples):
        momentum = rng.normal(size=z.shape)

        # Leapfrog integration
        z_new, p_new, grad_new = z.copy(), momentum.copy(), grad
        p_new = p_new - 0.5 * step_size * grad_new
        for step in range(num_steps):
            z_new = z_new + step_size * p_new
            energy_new, grad_new = neg_log_post_and_grad(z_new)
            if not np.isfinite(energy_new):
                break
            if step < num_steps - 1:
                p_new = p_new - step_size * grad_new

        # Accept or reject
        if np.isfinite(energy_new):
            p_new = p_new - 0.5 * step_size * grad_new
            current = energy + 0.5 * momentum @ momentum
            proposed = energy_new + 0.5 * p_new @ p_new
            if np.log(rng.uniform()) < current - proposed:
                z, energy, grad = z_new, energy_new, grad_new
                num_accepted += i >= num_burn_in

        if i >= num_burn_in:
            samples.append(z)

    return np.array(samples), num_accepted / num_samples


z_samples, acceptance_rate = hmc(
    neg_log_posterior_and_grad,
    z_init=np.zeros(len(free_names)),
    num_samples=1000,
    num_burn_in=200,
    step_size=0.4,
    num_steps=8,
    rng=np.random.default_rng(1),
)

theta_samples = theta_hat + z_samples @ chol.T

print(f"Acceptance rate: {acceptance_rate:.2f}")
```

A high acceptance rate means that the step size is small enough for the simulation to be accurate. We transform the
samples back to the original parameter scale and summarize them by their mean and standard deviation.

```{code-cell} ipython3
pd.DataFrame(
    {
        "true": true_params[free_names].to_numpy()[0],
        "posterior mean": theta_samples.mean(axis=0),
        "posterior sd": theta_samples.std(axis=0),
        "Laplace std. error": std_errors,
    },
    index=free_names,
)
```

For this model and data, the posterior standard deviations agree well with the Laplace standard errors, which means
that the Gaussian approximation from Part 2 was adequate. Finally, we plot the posterior samples for the pRF center
and size.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))

for ax, name in zip(axes, ["mu_x", "mu_y", "sigma"]):
    i = free_names.index(name)
    ax.hist(theta_samples[:, i], bins=30, color="lightgray")
    ax.axvline(true_params[name].iloc[0], color="black", label="True")
    ax.axvline(theta_hat[i], color="tab:blue", linestyle="--", label="scipy estimate")
    ax.set_xlabel(name)

axes[0].set_ylabel("Number of samples")
axes[0].legend()
fig.tight_layout()
```

## Conclusion

In this tutorial, we used a prfmodel model with our own estimation code. The pattern is always the same:

1. Wrap `model.call` in a function of a parameter vector, building a {py:class}`~prfmodel.utils.TensorFrame` from it.
2. Compute the quantity you need (here, a loss) with {py:mod}`keras.ops`.
3. Let the backend compute the gradient (here, with `tf.GradientTape`).

With this, we fitted the model with SciPy's L-BFGS-B optimizer, estimated standard errors with a Laplace approximation,
and drew posterior samples with a minimal Hamiltonian Monte Carlo sampler. The same pattern lets you use libraries
such as numpyro, blackjax, or tensorflow-probability for Bayesian estimation: they take a function like
`neg_log_posterior_and_grad` (or a model written with their own syntax around `model.call`) and handle the sampling
for you.
