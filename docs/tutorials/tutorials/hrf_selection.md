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

# How the hemodynamic response function shapes the predicted response

+++

**Author**: Blazej M. Baczkowski (b.baczkowski@esciencecenter.nl)

**Difficulty**: Beginner

+++

This tutorial introduces the library of canonical hemodynamic response functions (HRFs) in prfmodel, and shows how the HRF changes the response that a population receptive field (pRF) model predicts.

The shape of the HRF differs between brain regions and between individuals. A pRF model typically uses the same HRF (e.g., the Glover HRF) for all units. When the hemodynamic response of a unit peaks earlier or later than this HRF, the predicted response is shifted in time relative to the observed response, and the model fits that unit poorly. Instead of estimating the HRF parameters freely, we can describe the HRF by its position in a library of canonical HRFs. prfmodel ships the library of 20 canonical HRFs from GLMsingle (Prince et al., 2022), which spans the range of HRF shapes observed in the Natural Scenes Dataset (Allen et al., 2022). The {py:class}`~prfmodel.impulse.HRFLibraryImpulse` impulse model has a single, continuous parameter `hrf_shape`, a position in this library from 0 to 19. Whole numbers give an HRF from the library, so that the HRF can be searched in the same grid as the pRF parameters. Values in between give HRFs that are interpolated smoothly between neighbouring library HRFs, so that `hrf_shape` can afterwards be refined with stochastic gradient descent. The model is therefore not limited to the 20 library HRFs.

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

## The canonical HRF library

Let's start by looking at the HRFs in the library. We create an {py:class}`~prfmodel.impulse.HRFLibraryImpulse` model and predict the impulse response of all 20 HRFs. We sample them every 0.1 seconds (the native resolution of the library) and normalize them to a peak of one, so that their shapes are easy to compare.

```{code-cell} ipython3
import numpy as np
from prfmodel.impulse import HRFLibraryImpulse

library_model = HRFLibraryImpulse(resolution=0.1, norm="max")

all_hrfs = pd.DataFrame({"hrf_shape": np.arange(20)})
hrfs = library_model(all_hrfs)
times = np.asarray(library_model.get_frames())[0]

print(hrfs.shape)  # (num_hrfs, num_frames)
```

```{code-cell} ipython3
import matplotlib as mpl
import matplotlib.pyplot as plt

# The HRFs are ordered, so a single sequential hue encodes `hrf_shape`; the lightest steps are skipped so that every
# line stays visible against the white background
cmap = mpl.colors.ListedColormap(plt.cm.Blues(np.linspace(0.3, 1.0, 256)))
colors = cmap(np.linspace(0.0, 1.0, len(hrfs)))

fig, ax = plt.subplots(figsize=(7, 4))

for hrf, color in zip(hrfs, colors):
    ax.plot(times, hrf, color=color, linewidth=1.5)

ax.axhline(0.0, color="0.7", linewidth=0.8, zorder=0)
ax.set(xlabel="Time (s)", ylabel="Response (peak = 1)", xlim=(0, 30))
ax.spines[["top", "right"]].set_visible(False)
fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 19), cmap=cmap), ax=ax, label="hrf_shape")
plt.show()
```

The HRFs are ordered from early to late time-to-peak. HRFs with a low `hrf_shape` peak early and have a pronounced undershoot, while HRFs with a high `hrf_shape` peak late and return slowly to zero. Because neighbouring HRFs are similar, `hrf_shape` acts like a dial from fast to slow HRFs.

```{code-cell} ipython3
time_to_peak = pd.Series(times[hrfs.argmax(axis=1)], index=pd.Index(np.arange(20), name="hrf_shape"))
time_to_peak.to_frame("time_to_peak").T
```

## How the HRF changes the predicted response

To see how much the HRF matters, we predict the response of a single pRF to a bar stimulus that moves through a two-dimensional visual field, once with several HRFs from the library and once with the Glover HRF.

```{code-cell} ipython3
from prfmodel.examples import load_2d_prf_bar_stimulus

stimulus = load_2d_prf_bar_stimulus()
print(stimulus)
```

We create two Gaussian 2D pRF models that only differ in their impulse model. The first uses an {py:class}`~prfmodel.impulse.HRFLibraryImpulse`, the second a {py:class}`~prfmodel.impulse.TwoGammaImpulse` with its default parameters, the Glover HRF. Neither model sets the `resolution` of its impulse model, so both sample their HRF at the frame duration of the stimulus (0.9 seconds).

```{code-cell} ipython3
from prfmodel.impulse import TwoGammaImpulse
from prfmodel.models.prf import Gaussian2DPRFModel

hrf_library_model = Gaussian2DPRFModel(impulse_model=HRFLibraryImpulse())
glover_model = Gaussian2DPRFModel(impulse_model=TwoGammaImpulse())

print(hrf_library_model.parameter_names)
print(glover_model.parameter_names)
```

Both models have the pRF center (`mu_x`, `mu_y`) and size (`sigma`) and the `baseline` and `amplitude` of the scaling model. The library model has the additional parameter `hrf_shape`. The parameters of the Glover HRF are not listed because the {py:class}`~prfmodel.impulse.TwoGammaImpulse` supplies them as default parameters.

We choose one pRF and five HRFs from the library that cover the range from early to late time-to-peak.

```{code-cell} ipython3
prf_params = {"mu_x": 1.6, "mu_y": -0.8, "sigma": 1.0, "baseline": 0.0, "amplitude": 1.0}
hrf_indices = [0, 5, 10, 15, 19]

library_params = pd.DataFrame({**prf_params, "hrf_shape": hrf_indices})
glover_params = pd.DataFrame(prf_params, index=[0])

library_response = hrf_library_model(stimulus, library_params)
glover_response = glover_model(stimulus, glover_params)

print(library_response.shape, glover_response.shape)  # (num_units, num_frames)
```

We plot the predicted responses on top of each other.

```{code-cell} ipython3
frame_times = np.arange(library_response.shape[1]) * stimulus.frame_duration

fig, ax = plt.subplots(figsize=(10, 4))

for hrf_shape, response in zip(hrf_indices, library_response):
    label = f"hrf_shape = {hrf_shape} (peak at {time_to_peak[hrf_shape]:.1f} s)"
    ax.plot(frame_times, response, color=cmap(hrf_shape / 19), linewidth=1.5, label=label)

ax.plot(frame_times, glover_response[0], color="black", linewidth=2.0, linestyle="--", label="Glover HRF")

ax.set(xlabel="Time (s)", ylabel="Predicted response")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize="small")
plt.show()
```

All predictions respond to the same bar sweeps, but the response peaks later and is smoother for HRFs with a higher `hrf_shape`.

To quantify the difference, we correlate each prediction with the prediction of the Glover HRF. This is the measure that the default {py:class}`~prfmodel.fitters.losses.CorrelationLoss` of the {py:class}`~prfmodel.fitters.GridFitter` uses (with a flipped sign). A correlation below one means that, for this pRF, the Glover model cannot reproduce the response of a unit with this HRF exactly.

```{code-cell} ipython3
correlation_with_glover = [np.corrcoef(response, glover_response[0])[0, 1] for response in library_response]

pd.DataFrame(
    {
        "time_to_peak": time_to_peak[hrf_indices].to_numpy(),
        "correlation_with_glover": correlation_with_glover,
    },
    index=pd.Index(hrf_indices, name="hrf_shape"),
)
```

The correlation is highest for the library HRFs that peak at a similar time as the Glover HRF (about 5 seconds) and lower for HRFs that peak earlier.

+++

## HRFs between the library HRFs

`hrf_shape` does not have to be a whole number. Between whole numbers, the {py:class}`~prfmodel.impulse.HRFLibraryImpulse` interpolates between neighbouring library HRFs with a spline, so that the HRF changes smoothly from one library HRF to the next. We plot the HRFs between library HRFs 7 and 8.

```{code-cell} ipython3
between_shapes = [7.0, 7.25, 7.5, 7.75, 8.0]
between_hrfs = library_model(pd.DataFrame({"hrf_shape": between_shapes}))

fig, ax = plt.subplots(figsize=(7, 4))

for hrf_shape, hrf in zip(between_shapes, between_hrfs):
    is_library_hrf = hrf_shape == int(hrf_shape)
    ax.plot(
        times,
        hrf,
        color=cmap(hrf_shape / 19),
        linewidth=2.0 if is_library_hrf else 1.0,
        linestyle="-" if is_library_hrf else "--",
        label=f"hrf_shape = {hrf_shape}" + (" (library)" if is_library_hrf else ""),
    )

ax.set(xlabel="Time (s)", ylabel="Response (peak = 1)", xlim=(0, 15))
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize="small")
plt.show()
```

`hrf_shape` is therefore a continuous parameter, like the pRF center and size: every value between 0 and 19 gives an HRF, and the 20 library HRFs are points on this continuum rather than the only choices. Because the response changes smoothly with `hrf_shape`, `hrf_shape` can be estimated with stochastic gradient descent (SGD), starting from the library HRF selected by a grid search.

## Does refining the HRF with SGD improve the estimates?

A grid search over `"hrf_shape": np.arange(20)` can only select one of the 20 library HRFs. To see whether refining `hrf_shape` with SGD improves on this, we simulate units with a known HRF that lies between the library HRFs, fit them in three ways, and compare the estimates with the truth:

1. **Grid search:** a grid search over the pRF parameters and the 20 library HRFs, followed by least squares for `baseline` and `amplitude`.
2. **SGD, HRF fixed:** SGD starting from the grid search estimates that refines the pRF parameters but keeps `hrf_shape` at the selected library HRF.
3. **SGD, HRF refined:** the same SGD, but `hrf_shape` is refined as well.

Fits 2 and 3 only differ in whether `hrf_shape` is refined, so comparing them shows the benefit of refining the HRF itself, separately from refining the pRF.

We simulate 200 units with random pRF centers and sizes and an `hrf_shape` drawn uniformly between 0 and 19, so that almost no unit has a library HRF. We add Gaussian noise with the same standard deviation as the response of each unit, which gives an R-squared of about 0.5 for the true model, similar to responsive vertices in fMRI data.

```{code-cell} ipython3
rng = np.random.default_rng(seed=2025)
num_units = 200

true_params = pd.DataFrame(
    {
        "mu_x": rng.uniform(-2.5, 2.5, num_units),
        "mu_y": rng.uniform(-2.5, 2.5, num_units),
        "sigma": rng.uniform(0.5, 2.0, num_units),
        "baseline": 0.0,
        "amplitude": 1.0,
        "hrf_shape": rng.uniform(0.0, 19.0, num_units),
    }
)

true_response = np.asarray(hrf_library_model(stimulus, true_params))
noise_sd = true_response.std(axis=1, keepdims=True)
simulated_response = true_response + rng.normal(size=true_response.shape) * noise_sd
```

First, the grid search over the pRF parameters and the library HRFs, followed by least squares.

```{code-cell} ipython3
from prfmodel.fitters import GridFitter, LeastSquaresFitter, grid_values_2d_prf

grid_values = grid_values_2d_prf(stimulus, num_mu=11, mu_extent=1.0, num_sigma=8, sigma_range=(0.3, 3.0)) | {
    "baseline": [0.0],
    "amplitude": [1.0],
    "hrf_shape": np.arange(20),
}

_, grid_params = GridFitter(model=hrf_library_model, stimulus=stimulus, compile_step=True).fit(
    data=simulated_response, parameter_values=grid_values, batch_size=20
)

_, grid_params = LeastSquaresFitter(model=hrf_library_model, stimulus=stimulus).fit(
    data=simulated_response,
    parameters=grid_params,
    slope_name="amplitude",
    intercept_name="baseline",
)
```

### Keeping `hrf_shape` inside the library

Before we refine `hrf_shape` with SGD, we need to make sure that it stays inside the library. SGD changes the parameters in small steps and knows nothing about their valid range, so a step can move `hrf_shape` below 0 or above 19. There, the impulse model clips `hrf_shape` to the nearest end of the library: the predicted response no longer changes with `hrf_shape`, its gradient is zero, and the estimate gets stuck at an invalid value.

To avoid this, we let SGD work on an unbounded scale instead and map every value on that scale back into the library. A {py:class}`~prfmodel.fitters.adapter.ParameterConstraint` with a lower bound of 0 and an upper bound of 19 does this with a scaled logistic function (sigmoid), which maps any number to a value between the two bounds:

$$\mathtt{hrf\_shape} = \frac{19}{1 + e^{-u}},$$

where $u$ is the value on the unbounded scale. Its reverse, the scaled logit $u = \log(\mathtt{hrf\_shape} / (19 - \mathtt{hrf\_shape}))$, turns the starting values into values on the unbounded scale.

```{code-cell} ipython3
from prfmodel.fitters.adapter import ParameterConstraint

# The grid search includes the ends of the library, so we move starting values on them slightly inside
hrf_shape_constraint = ParameterConstraint(["hrf_shape"], lower=0.0, upper=19.0, margin=0.001)

hrf_shapes = pd.DataFrame({"hrf_shape": [0.0, 1.0, 7.0, 18.0, 19.0]})
on_unbounded_scale = hrf_shape_constraint.transform(hrf_shapes, dtype="float64")
back_in_library = hrf_shape_constraint.inverse(on_unbounded_scale, dtype="float64")

pd.DataFrame(
    {
        "hrf_shape": hrf_shapes["hrf_shape"],
        "unbounded scale": on_unbounded_scale["hrf_shape"],
        "back in library": back_in_library["hrf_shape"],
    }
)
```

Values inside the library come back unchanged. The ends of the library, 0 and 19, have no counterpart on the unbounded scale: the logit of 0 is minus infinity. By default, the constraint therefore raises an error for starting values on a bound. This matters, because a grid search often selects the first or last library HRF. With the `margin` argument, the constraint instead moves starting values on (or very close to) a bound slightly inside, by the margin times the distance between the bounds, here by 0.001 × 19 = 0.019. This changes the HRF by a negligible amount.

In the other direction, every value on the unbounded scale lands inside the library, however far SGD moves it:

```{code-cell} ipython3
hrf_shape_constraint.inverse(pd.DataFrame({"hrf_shape": [-20.0, -2.0, 0.0, 2.0, 20.0]}), dtype="float64")
```

Next, the two SGD fits. Both log-transform `sigma` to keep it positive. The fit that refines `hrf_shape` also uses the constraint above, which keeps `hrf_shape` between 0 and 19 during the optimization.

```{code-cell} ipython3
from keras import ops
from keras.optimizers import Adam
from prfmodel.fitters import SGDFitter
from prfmodel.fitters.adapter import Adapter, ParameterTransform

sigma_transform = ParameterTransform(["sigma"], ops.log, ops.exp)

_, sgd_fixed_params = SGDFitter(
    model=hrf_library_model,
    stimulus=stimulus,
    adapter=Adapter([sigma_transform]),
    optimizer=Adam(learning_rate=0.01),
    compile_step=True,
).fit(data=simulated_response, init_parameters=grid_params, fixed_parameters=["hrf_shape"], num_steps=500)

_, sgd_refined_params = SGDFitter(
    model=hrf_library_model,
    stimulus=stimulus,
    adapter=Adapter([sigma_transform, hrf_shape_constraint]),
    optimizer=Adam(learning_rate=0.01),
    compile_step=True,
).fit(data=simulated_response, init_parameters=grid_params, num_steps=500)
```

We plot the estimated against the true `hrf_shape`. The grid search can only select whole numbers, so its estimates form a staircase around the diagonal. Refined estimates that lie closer to the diagonal than the staircase are an improvement.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), sharex=True, sharey=True)

for ax, params, title in zip(axes, [grid_params, sgd_refined_params], ["Grid search", "SGD, HRF refined"]):
    ax.plot([0, 19], [0, 19], color="0.7", linewidth=1.0, zorder=0)
    ax.scatter(true_params["hrf_shape"], params["hrf_shape"], s=10, color="#3b6ea8")
    ax.set(title=title, xlabel="True hrf_shape", aspect="equal")
    ax.spines[["top", "right"]].set_visible(False)

axes[0].set(ylabel="Estimated hrf_shape")
plt.show()
```

To summarize the three fits, we compute for each unit the error of `hrf_shape`, the distance between the estimated and the true pRF center, and the R-squared of the predicted response. We compute the R-squared with respect to the true (noise-free) response rather than the simulated (noisy) response, so that a fit is not rewarded for fitting the noise.

```{code-cell} ipython3
from prfmodel.utils import calculate_r_squared

fits = {"Grid search": grid_params, "SGD, HRF fixed": sgd_fixed_params, "SGD, HRF refined": sgd_refined_params}


def summarize(params: pd.DataFrame) -> dict:
    """Median errors of the estimates and median R-squared with respect to the true response."""
    columns = ["hrf_shape", "mu_x", "mu_y"]
    estimated, true = params[columns].to_numpy(), true_params[columns].to_numpy()
    hrf_shape_error = np.abs(estimated[:, 0] - true[:, 0])
    center_error = np.hypot(estimated[:, 1] - true[:, 1], estimated[:, 2] - true[:, 2])
    r_squared = calculate_r_squared(true_response, hrf_library_model(stimulus, params))
    return {
        "hrf_shape_error": np.median(hrf_shape_error),
        "center_error": np.median(center_error),
        "r_squared_true_response": np.median(r_squared),
    }


pd.DataFrame({name: summarize(params) for name, params in fits.items()}).T
```

The table shows the medians across units. The error of `hrf_shape` is the same for the grid search and the SGD fit with the HRF fixed, because both use the selected library HRF.

Refining the pRF parameters with SGD clearly improves on the grid search: the pRF centers move closer to the truth and the predicted response explains more of the true response. Refining `hrf_shape` as well improves the estimates only slightly. The reason is visible in the median error of the grid search, which is larger than 0.5. If the grid search always selected the library HRF nearest to the true HRF, its error would never exceed 0.5. With this amount of noise, it often selects a library HRF further away, for example because a later HRF can partly be traded for a shifted pRF center. SGD refines the estimates locally around the grid search estimate and cannot correct such a choice. Compared to these errors, the step between neighbouring library HRFs is small.

In other words, at a noise level that is typical for fMRI data, the grid search over the 20 library HRFs already comes close, and refining `hrf_shape` between the library HRFs adds little. Refining `hrf_shape` with SGD pays off more when the noise is low enough for the grid search to select a library HRF next to the true HRF. Try a lower `noise_sd` (e.g., `0.2 * true_response.std(axis=1, keepdims=True)`) to see how the comparison changes for less noisy data.

+++

## Conclusion

In this tutorial, we looked at the library of 20 canonical HRFs from GLMsingle and saw that the same pRF predicts a noticeably different response depending on the HRF. With simulated data, we compared selecting a library HRF with a grid search to refining `hrf_shape` between the library HRFs with SGD. The example {doc}`Estimating the hemodynamic response function for each vertex in fMRI data from a visual experiment </tutorials/examples/prf_2d_fmri_hrf_selection>` shows how to select the best fitting library HRF for each vertex with a grid search, how to refine it between the library HRFs, and compares the estimated HRFs between visual areas.

+++

## References

+++

Allen, E. J., St-Yves, G., Wu, Y., Breedlove, J. L., Prince, J. S., Dowdle, L. T., Nau, M., Caron, B., Pestilli, F., Charest, I., Hutchinson, J. B., Naselaris, T., & Kay, K. (2022). A massive 7T fMRI dataset to bridge cognitive neuroscience and artificial intelligence. *Nature Neuroscience, 25*(1), 116–126. https://doi.org/10.1038/s41593-021-00962-x

Prince, J. S., Charest, I., Kurzawski, J. W., Pyles, J. A., Tarr, M. J., & Kay, K. N. (2022). Improving the accuracy of single-trial fMRI response estimates using GLMsingle. *eLife, 11*, e77599. https://doi.org/10.7554/eLife.77599
