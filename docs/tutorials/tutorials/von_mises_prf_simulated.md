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

# How to fit a von Mises population receptive field model to a circular stimulus dimension

+++

**Author**: Blazej M. Baczkowski (b.baczkowski@esciencecenter.nl)

**Difficulty**: Beginner

+++

This tutorial explains how to fit a von Mises population receptive field (pRF) model to simulated data.

Many stimulus dimensions are circular: polar angle in the visual field, the direction of motion, or the hue on a color
wheel. On a circle, the two ends of the range are the same point: an angle of $-\pi$ is the same as $\pi$, and an
angle just below $\pi$ is close to an angle just above $-\pi$. A one-dimensional Gaussian pRF does not know this. It
treats the stimulus dimension as a line, so a pRF tuned close to one end of the range does not respond to stimuli
just across the edge. The von Mises pRF is the circular counterpart of the Gaussian pRF: its tuning profile wraps
around.

+++

Because prfmodel uses Keras for model fitting, we need to make sure that a backend is installed before we begin.
In this tutorial, we use the TensorFlow backend.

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

## Defining the stimulus

We simulate a polar angle mapping experiment: a wedge rotates around the fixation point, first counterclockwise and
then clockwise, with blank periods in between. Rotating in both directions is common in polar angle mapping, because
it separates the preferred angle of a pRF from the delay of the hemodynamic response.

The stimulus grid holds the polar angles that the wedge can cover. The angles must be in radians and cover the circle
evenly. We use `endpoint=False`, so that $-\pi$ and $\pi$ are not both in the grid: they are the same angle.

```{code-cell} ipython3
import numpy as np

num_angles = 36  # Grid spacing of 10 degrees
angles = np.linspace(-np.pi, np.pi, num_angles, endpoint=False)

wedge_width = 5  # The wedge covers 5 neighbouring grid angles (50 degrees)
num_cycles = 2  # Number of full rotations per direction
num_blank = 10  # Number of blank frames before, between, and after the rotations


def rotating_wedge(direction: int) -> np.ndarray:
    """Return frames of a wedge that moves one grid angle per frame (1 = counterclockwise, -1 = clockwise)."""
    frames = []
    for step in range(num_cycles * num_angles):
        frame = np.zeros(num_angles)
        # Indices wrap around, so the wedge moves smoothly across -pi and pi
        frame[(direction * step + np.arange(wedge_width)) % num_angles] = 1.0
        frames.append(frame)
    return np.stack(frames)


blank = np.zeros((num_blank, num_angles))
design = np.concatenate([blank, rotating_wedge(1), blank, rotating_wedge(-1), blank])
design.shape
```

The design has one row per time frame and one column per grid angle. We combine the design and the grid into a
{py:class}`~prfmodel.stimuli.PRFStimulus`. The grid needs a trailing axis of size one, because it has one dimension.
Each frame lasts 1.5 seconds (e.g., one TR).

```{code-cell} ipython3
from prfmodel.stimuli import PRFStimulus

stimulus = PRFStimulus(
    design=design,
    grid=np.expand_dims(angles, 1),
    frame_duration=1.5,
    dimension_labels=["polar angle (rad)"],
)
print(stimulus)
```

We can visualize the stimulus using {py:func}`prfmodel.plotting.plot_1d_prf_stimulus`. Bright cells show the grid
angles that the wedge covers in each frame. In the counterclockwise rotation, the wedge leaves the top of the plot
(close to $\pi$) and immediately reappears at the bottom (close to $-\pi$).

```{code-cell} ipython3
import matplotlib.pyplot as plt
from prfmodel.plotting import plot_1d_prf_stimulus

fig, ax = plot_1d_prf_stimulus(stimulus, figsize=(9, 4))
tick_index = np.arange(0, num_angles, 9)
_ = ax.set_yticks(tick_index, labels=[f"{angle:.2f}" for angle in angles[tick_index]])
```

## Defining the von Mises pRF model

The von Mises pRF has two parameters: the preferred angle `mu` and the concentration `kappa`. Its tuning profile
is the von Mises density

$$f(\theta) = \frac{e^{\kappa \cos(\theta - \mu)}}{2 \pi I_0(\kappa)},$$

where $I_0$ is the modified Bessel function of order zero. Larger values of `kappa` give narrower tuning, and `kappa`
equal to zero gives a flat profile. For large `kappa`, the profile approaches a Gaussian with standard deviation
$\sigma = 1 / \sqrt{\kappa}$, so `kappa` plays the role of an inverse pRF size.

Let's compare the tuning profiles of a von Mises pRF and a Gaussian pRF with the same center close to $\pi$ using the
tuning models {py:class}`~prfmodel.models.prf.VonMises1DPRFTuning` and
{py:class}`~prfmodel.models.prf.Gaussian1DPRFTuning`.

```{code-cell} ipython3
from prfmodel.models.prf import Gaussian1DPRFTuning
from prfmodel.models.prf import VonMises1DPRFTuning

mu = 2.9
kappa = 3.0

von_mises_profile = VonMises1DPRFTuning()(stimulus, pd.DataFrame({"mu": [mu], "kappa": [kappa]}))
gaussian_profile = Gaussian1DPRFTuning()(stimulus, pd.DataFrame({"mu": [mu], "sigma": [1 / np.sqrt(kappa)]}))

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(angles, von_mises_profile[0], marker="o", label="von Mises")
ax.plot(angles, gaussian_profile[0], marker="o", label="Gaussian")
ax.axvline(mu, color="grey", linestyle="--", label="mu")
ax.set_xlabel("Polar angle (rad)")
ax.set_ylabel("pRF response")
_ = ax.legend()
```

Both profiles peak at `mu`. The von Mises profile wraps around: it also responds to the angles just above $-\pi$
on the left of the plot, because they are close to `mu` on the circle. The Gaussian profile is cut off at the edge of
the range.

+++

To simulate a neural response, we use the canonical {py:class}`~prfmodel.models.prf.VonMises1DPRFModel`. Like the
other canonical pRF models, it encodes the tuning profile with the stimulus design, convolves the encoded response
with an impulse response, and scales the result.

```{code-cell} ipython3
from prfmodel.models.prf import VonMises1DPRFModel

prf_model = VonMises1DPRFModel()
prf_model.parameter_names
```

The parameters `delay`, `dispersion`, `undershoot`, `u_dispersion`, `ratio`, and `weight_deriv` determine the impulse
response; the two-gamma parameters default to the Glover HRF parameter set (see
{py:func}`~prfmodel.impulse.defaults.default_two_gamma_impulse_glover_hrf`), so we only set `weight_deriv`. The
parameters `baseline` and `amplitude` shift and scale the convolved response. We simulate a pRF that prefers an angle
close to $\pi$, so that its response depends on the wraparound.

```{code-cell} ipython3
true_params = pd.DataFrame(
    {
        "mu": [mu],
        "kappa": [kappa],
        # delay, dispersion, undershoot, u_dispersion, and ratio use the default Glover HRF parameters
        "weight_deriv": [-0.5],
        "baseline": [10.0],
        "amplitude": [1.2],
    },
)

simulated_response = prf_model(stimulus, true_params)
```

To check the simulated response, we plot it together with the stimulus timing. The shaded frames are those in which
the wedge covers the grid angle closest to the preferred angle `mu`, and the dashed lines mark the start of each
rotation.

```{code-cell} ipython3
# Grid angle closest to mu on the circle
mu_index = np.argmin(np.abs(np.angle(np.exp(1j * (angles - mu)))))
covers_mu = design[:, mu_index] > 0
frames = np.arange(design.shape[0])

fig, ax = plt.subplots(figsize=(9, 3.5))
ax.plot(frames, simulated_response[0], color="black")
ax.fill_between(
    frames, 0, 1, where=covers_mu, transform=ax.get_xaxis_transform(), alpha=0.2, label="Wedge covers mu"
)

ccw_start = num_blank
cw_start = 2 * num_blank + num_cycles * num_angles
for start, label in [(ccw_start, "counterclockwise"), (cw_start, "clockwise")]:
    ax.axvline(start, color="grey", linestyle="--")
    ax.text(start + 1, 0.95, label, transform=ax.get_xaxis_transform(), va="top")

ax.set_xlabel("Time frame")
ax.set_ylabel("Simulated response")
_ = ax.legend(loc="lower right")
```

The response has six peaks:

- Four full peaks, two in each rotation direction, follow the shaded frames in which the wedge passes the preferred
  angle. Each peak lags a few frames behind the stimulus because of the delay of the hemodynamic response.
- Two smaller peaks appear at the start of the counterclockwise rotation and at the end of the clockwise rotation.
  Both rotations start with the wedge at $-\pi$, just across the edge from the preferred angle close to $\pi$. Because
  the pRF wraps around, the wedge drives it at the start of the counterclockwise rotation, as it moves away from the
  pRF, and at the end of the clockwise rotation, as it moves towards the pRF but the stimulus stops before it passes.

+++

## Fitting the von Mises pRF model

We fit the model in three steps, like the other pRF models:

- A **grid search** over `mu` and `kappa` finds good starting values.
- **Least squares** estimates `amplitude` and `baseline` for the best grid point.
- **Stochastic gradient descent** (SGD) refines all estimates together.

+++

### Grid search

For `mu`, the grid angles of the stimulus are a natural choice: they cover the circle evenly and do not contain
$-\pi$ and $\pi$ twice. For `kappa`, we use log-spaced values, because the width of the profile changes most at small
values of `kappa`.

```{code-cell} ipython3
from prfmodel.fitters import GridFitter

param_values = {
    "mu": angles,
    "kappa": np.geomspace(0.5, 50.0, 12),
    # delay, dispersion, undershoot, u_dispersion, and ratio use the default Glover HRF parameters
    "weight_deriv": -0.5,
    "baseline": 0.0,
    "amplitude": 1.0,
}

grid_fitter = GridFitter(
    model=prf_model,
    stimulus=stimulus,
    compile_step=True,  # Setting 'compile_step=True' speeds up the fitting
)

grid_history, grid_params = grid_fitter.fit(
    data=simulated_response,
    parameter_values=param_values,
    batch_size=36,
)
grid_params
```

The grid search evaluates $36 \times 12 = 432$ parameter combinations. Because the true parameters are not in the
grid, the estimates are the closest grid point.

+++

### Least squares

Next, we estimate `amplitude` and `baseline` with least squares.

```{code-cell} ipython3
from prfmodel.fitters import LeastSquaresFitter
from prfmodel.plotting import plot_observed_predicted

ls_fitter = LeastSquaresFitter(model=prf_model, stimulus=stimulus)

ls_history, ls_params = ls_fitter.fit(
    data=simulated_response,
    parameters=grid_params,
    slope_name="amplitude",
    intercept_name="baseline",
)

ls_pred_response = prf_model(stimulus, ls_params)

plot_observed_predicted(
    simulated_response[0], {"Predicted (grid + least squares)": ls_pred_response[0]}, observed_label="True"
);
```

### Stochastic gradient descent

Finally, we refine all estimates with SGD. The concentration `kappa` must not be negative, so we fit it on the log
scale with a {py:class}`~prfmodel.fitters.adapter.ParameterTransform`: SGD optimizes $\log(\kappa)$, which can take any
value, and the model receives $\kappa = e^{\log(\kappa)}$, which is always positive.

The preferred angle `mu` needs no transform: the profile is periodic, so any value of `mu` describes a valid pRF.

```{code-cell} ipython3
from keras import ops
from prfmodel.fitters import SGDFitter
from prfmodel.fitters.adapter import Adapter, ParameterTransform

adapter = Adapter([ParameterTransform(["kappa"], ops.log, ops.exp)])

sgd_fitter = SGDFitter(
    model=prf_model,
    stimulus=stimulus,
    adapter=adapter,
    compile_step=True,
)

sgd_history, sgd_params = sgd_fitter.fit(
    data=simulated_response,
    init_parameters=ls_params,
    fixed_parameters=["weight_deriv"],
)
sgd_params
```

The fit is done at this point. What follows does not change it; it only writes the estimated preferred angle in a
standard form.

The model uses `mu` only inside $\cos(\theta - \mu)$, and the cosine repeats every $2 \pi$. So `mu`, `mu + 2π`, and
`mu - 2π` predict exactly the same response: they describe the same pRF, just like 370° points in the same direction as
10°. SGD does not know this. For a pRF close to $\pi$, a step can move `mu` from, say, 3.1 to 3.2, which is past
$\pi \approx 3.14$. The fit is still correct, but the estimate is outside the range $[-\pi, \pi)$ of the stimulus grid.
Written inside the range, the same angle is $3.2 - 2 \pi \approx -3.08$.

To report every estimate in $[-\pi, \pi)$, we wrap `mu` back into the range, like reading 25 o'clock as 1 o'clock:

1. Add $\pi$, so that the range starts at 0 instead of $-\pi$ (3.2 becomes 6.34).
2. Take the remainder after dividing by $2 \pi$, which removes all full turns and lands in $[0, 2 \pi)$ (6.34 becomes
   0.06).
3. Subtract $\pi$ again, to shift back to $[-\pi, \pi)$ (0.06 becomes -3.08).

An estimate that is already inside the range is unchanged. In this tutorial, SGD did not move `mu` past the edge, so
the step has no effect here. On real data with many pRFs, some of them close to $\pm\pi$, it can.

```{code-cell} ipython3
# Shift to [0, 2π), remove full turns, and shift back to [-π, π)
sgd_params["mu"] = (sgd_params["mu"] + np.pi) % (2 * np.pi) - np.pi

pd.concat([true_params, sgd_params], keys=["true", "estimated"])[["mu", "kappa", "baseline", "amplitude"]]
```

SGD recovers the true parameters. The predicted response aligns with the simulated response.

```{code-cell} ipython3
sgd_pred_response = prf_model(stimulus, sgd_params)

plot_observed_predicted(simulated_response[0], {"Predicted (SGD)": sgd_pred_response[0]}, observed_label="True");
```

## Why not a Gaussian pRF?

To see why the wraparound matters, we fit a {py:class}`~prfmodel.models.prf.Gaussian1DPRFModel` to the same
simulated response with the same grid search and least squares steps.

```{code-cell} ipython3
from prfmodel.models.prf import Gaussian1DPRFModel

gaussian_model = Gaussian1DPRFModel()

gaussian_grid_fitter = GridFitter(model=gaussian_model, stimulus=stimulus, compile_step=True)

_, gaussian_grid_params = gaussian_grid_fitter.fit(
    data=simulated_response,
    parameter_values={
        "mu": angles,
        "sigma": np.geomspace(0.1, 2.0, 12),
        "weight_deriv": -0.5,
        "baseline": 0.0,
        "amplitude": 1.0,
    },
    batch_size=36,
)

_, gaussian_params = LeastSquaresFitter(model=gaussian_model, stimulus=stimulus).fit(
    data=simulated_response,
    parameters=gaussian_grid_params,
    slope_name="amplitude",
    intercept_name="baseline",
)

gaussian_pred_response = gaussian_model(stimulus, gaussian_params)


def r_squared(observed: np.ndarray, predicted: np.ndarray) -> float:
    """Return the proportion of variance in the observed response that the prediction explains."""
    return 1 - np.sum((observed - predicted) ** 2) / np.sum((observed - observed.mean()) ** 2)


print(f"R² von Mises (grid + least squares): {r_squared(simulated_response[0], ls_pred_response[0]):.3f}")
print(f"R² Gaussian (grid + least squares):  {r_squared(simulated_response[0], gaussian_pred_response[0]):.3f}")

plot_observed_predicted(
    simulated_response[0],
    {
        "Predicted (von Mises, grid + least squares)": ls_pred_response[0],
        "Predicted (Gaussian, grid + least squares)": gaussian_pred_response[0],
    },
    observed_label="True",
);
```

The Gaussian pRF cannot respond to the wedge on both sides of the edge of the range at the same time, so it misses
part of each response peak. A pRF tuned far from the edge would be fitted well by both models. The difference
appears for pRFs close to the edge, and for broad pRFs that extend across it.

+++

## Conclusion

In this tutorial, we fitted a von Mises pRF model to a simulated response to a rotating wedge. We defined a circular
stimulus with a grid of angles in radians that covers the circle evenly, and used the
{py:class}`~prfmodel.models.prf.VonMises1DPRFModel` to simulate a pRF tuned close to the edge of the angle range.

We fitted the model with a grid search over `mu` and `kappa`, least squares for `amplitude` and `baseline`, and SGD
with a log transform that keeps `kappa` positive. After SGD, we wrapped the preferred angle `mu` back into
$[-\pi, \pi)$.

Finally, we showed that a Gaussian pRF cannot capture the response of a pRF close to the edge of a circular range,
because its tuning profile does not wrap around.

