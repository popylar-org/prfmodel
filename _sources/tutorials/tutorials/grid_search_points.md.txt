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

# Grid search over polar and arbitrary pRF centers

+++

**Author**: Blazej M. Baczkowski (b.baczkowski@esciencecenter.nl)

**Difficulty**: Intermediate

+++

A grid search is a common first step when fitting population receptive field (pRF) models: it tries many candidate
pRF centers and sizes and picks, for every unit, the candidate whose prediction correlates best with the data. The
default grid of {py:func}`prfmodel.fitters.grid_values_2d_prf` is rectangular: it combines every value of `mu_x` with
every value of `mu_y` (their Cartesian product), so the candidate centers are spread evenly across the visual field.

In early visual cortex, pRFs tend to be smaller near the stimulus center and larger in the periphery, and many pRF
centers are located near the stimulus center. Large pRFs cover a broad area, so shifting their centers slightly often
changes their predicted responses only slightly; a relatively coarse sampling of peripheral centers may therefore be
sufficient. Small pRFs are more spatially selective, so small shifts in their centers can substantially change their
predicted responses; denser sampling near the stimulus center can help identify their locations more precisely.

This tutorial shows how to:

1. Create a **polar grid** with candidate centers on rings around fixation that are dense near it and sparse in the
   periphery.
2. Compare the rectangular and the polar grid on simulated data.
3. Adjust the polar grid.
4. Run a grid search over **any set of points**, and over parameters that vary together.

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

## Rectangular and polar grids

We use the example bar stimulus included in the package. It spans about -4 to 4 degrees of visual angle in `x` and
`y`, with fixation at (0, 0).

```{code-cell} ipython3
from prfmodel.examples import load_2d_prf_bar_stimulus

stimulus = load_2d_prf_bar_stimulus()
print(stimulus)
```

We create grid values for both grids from the stimulus. With `mu_extent=1.0`, the candidate centers of both grids
reach the edge of the stimulus. We choose the sizes so that both grids have a similar number of candidate centers.

```{code-cell} ipython3
from prfmodel.fitters import grid_values_2d_prf, grid_values_2d_prf_polar

rect_values = grid_values_2d_prf(stimulus, num_mu=21, mu_extent=1.0, num_sigma=20)
polar_values = grid_values_2d_prf_polar(stimulus, num_eccentricity=16, mu_extent=1.0, num_sigma=20)

print("Rectangular grid keys:", list(rect_values))
print("Polar grid keys:", list(polar_values))
```

The two grids are stored differently:

- The rectangular grid has separate values for `mu_x` and `mu_y`. The {py:class}`~prfmodel.fitters.GridFitter` tries
  **every combination** of them, which gives a rectangular grid of $21 \times 21 = 441$ centers.
- The polar grid stores the centers under the tuple key `("mu_x", "mu_y")`, as an array with one row per center and one
  column per parameter. The `GridFitter` tries each **row** as one candidate center, so the coordinates vary together
  instead of being combined.

In both cases, every center is tried with every value of `sigma`.

```{code-cell} ipython3
import numpy as np

rect_x, rect_y = np.meshgrid(rect_values["mu_x"], rect_values["mu_y"])
rect_centers = np.stack([rect_x.ravel(), rect_y.ravel()], axis=1)
polar_centers = polar_values[("mu_x", "mu_y")]

print("Rectangular grid:", len(rect_centers), "centers")
print("Polar grid:", len(polar_centers), "centers")
```

Let's plot the candidate centers of both grids. The dashed square marks the edge of the stimulus.

```{code-cell} ipython3
import matplotlib.pyplot as plt

stim_x = stimulus.grid[0, :, 1]
stim_y = stimulus.grid[:, 0, 0]


def plot_centers(ax, centers, title):
    ax.scatter(centers[:, 0], centers[:, 1], s=4)
    ax.add_patch(
        plt.Rectangle(
            (stim_x.min(), stim_y.min()),
            np.ptp(stim_x),
            np.ptp(stim_y),
            fill=False,
            linestyle="--",
            color="gray",
        )
    )
    ax.set_aspect("equal")
    ax.set_xlabel("x (deg)")
    ax.set_ylabel("y (deg)")
    ax.set_title(title)


fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), sharex=True, sharey=True)
plot_centers(axes[0], rect_centers, f"Rectangular ({len(rect_centers)} centers)")
plot_centers(axes[1], polar_centers, f"Polar ({len(polar_centers)} centers)")
fig.tight_layout()
```

The rectangular grid spaces its centers evenly. The polar grid places them on log-spaced rings: the rings are close
together near fixation and further apart in the periphery. The number of points per ring is chosen so that the grid
cells are roughly square at every eccentricity. Because the outer edge of the polar grid is a circle, the corners of
the stimulus are not covered with `mu_extent=1.0`; we come back to this below.

+++

## Comparing the grids on simulated data

To compare the grids, we simulate pRFs whose properties resemble early visual cortex: many pRFs near fixation
(eccentricities are log-uniform between 0.2 and 3.5 degrees) and sizes that grow with eccentricity.

```{code-cell} ipython3
from prfmodel.models.prf import Gaussian2DPRFModel

rng = np.random.default_rng(seed=1)
num_units = 300

true_eccentricity = np.exp(rng.uniform(np.log(0.2), np.log(3.5), num_units))
true_angle = rng.uniform(-np.pi, np.pi, num_units)

true_params = pd.DataFrame(
    {
        "mu_x": true_eccentricity * np.cos(true_angle),
        "mu_y": true_eccentricity * np.sin(true_angle),
        "sigma": 0.1 + 0.2 * true_eccentricity,
        # delay, dispersion, undershoot, u_dispersion, and ratio use the default Glover HRF parameters
        "weight_deriv": -0.5,
        "baseline": 0.0,
        "amplitude": 1.0,
    }
)

prf_model = Gaussian2DPRFModel()
simulated_response = np.asarray(prf_model(stimulus, true_params))

# Add Gaussian noise with a standard deviation of half the standard deviation of each simulated response
noise_scale = 0.5 * simulated_response.std(axis=1, keepdims=True)
noisy_response = simulated_response + rng.normal(scale=noise_scale, size=simulated_response.shape)
```

We fit the noisy responses with both grids. The values for the impulse and scaling parameters are the same for both.
The default loss of the `GridFitter` is the correlation, which does not depend on `baseline` and `amplitude`.

```{code-cell} ipython3
from prfmodel.fitters import GridFitter

fixed_values = {"weight_deriv": -0.5, "baseline": 0.0, "amplitude": 1.0}

grid_fitter = GridFitter(model=prf_model, stimulus=stimulus)

_, rect_params = grid_fitter.fit(
    data=noisy_response,
    parameter_values=rect_values | fixed_values,
    batch_size=1000,
)
_, polar_params = grid_fitter.fit(
    data=noisy_response,
    parameter_values=polar_values | fixed_values,
    batch_size=1000,
)
```

The estimated parameters look the same for both grids: one row per unit, with columns `mu_x`, `mu_y`, and `sigma`.

```{code-cell} ipython3
polar_params.head()
```

For each unit, we calculate the distance between the estimated and the true pRF center and compare it between the
grids in three eccentricity bands.

```{code-cell} ipython3
def center_error(params):
    return np.hypot(params["mu_x"] - true_params["mu_x"], params["mu_y"] - true_params["mu_y"])


errors = pd.DataFrame(
    {
        "eccentricity band": pd.cut(true_eccentricity, bins=[0.0, 0.5, 1.5, 4.0]),
        "rectangular": center_error(rect_params),
        "polar": center_error(polar_params),
    }
)

median_errors = errors.groupby("eccentricity band", observed=True).median()
median_errors
```

```{code-cell} ipython3
ax = median_errors.plot.bar(rot=0, figsize=(6, 4))
ax.set_ylabel("Median center error (deg)")
ax.set_title("Center error of the grid search");
```

With about the same number of candidates, the polar grid recovers the centers of the small pRFs near fixation more
accurately, because its candidates are closer together there. In the periphery, its candidates are further apart than
those of the rectangular grid, but the pRFs there are large, so the grid search can afford a coarser grid. The grid
search only gives starting values: in a real analysis, least-squares or SGD refine them afterwards (see
{doc}`css_prf_simulated`). Good starting values make this refinement faster and less likely to end in a local
minimum.

+++

## Adjusting the polar grid

{py:func}`~prfmodel.fitters.grid_values_2d_prf_polar` is a shortcut: it creates the centers with
{py:func}`~prfmodel.fitters.polar_points` and passes them to {py:func}`~prfmodel.fitters.grid_values_prf_points`,
which adds the values for `sigma`. The following arguments control the centers:

- `num_eccentricity`: the number of rings.
- `mu_extent`: the radius of the outer ring relative to half the extent of the stimulus. With `1.0`, the outer ring
  reaches the edge of the stimulus; with `2.0` (the default), it reaches twice as far, like the default rectangular
  grid. Centers outside the stimulus help to find pRFs that only partly overlap with it.
- `eccentricity_range`: the radii of the smallest and the largest ring, instead of `mu_extent`. By default, the
  smallest ring has a radius of two grid spacings of the stimulus.
- `num_polar_angle`: the number of points on each ring. By default, it is chosen for roughly square grid cells and
  rounded to a multiple of four, so that there are points on the horizontal and vertical meridians.

We use `polar_points` directly to plot the centers for a few settings.

```{code-cell} ipython3
from prfmodel.fitters import polar_points

settings = {
    "num_eccentricity=8": {"num_eccentricity": 8, "mu_extent": 1.0},
    "num_eccentricity=24": {"num_eccentricity": 24, "mu_extent": 1.0},
    "mu_extent=2.0 (default)": {"num_eccentricity": 16},
    "eccentricity_range=(0.5, 4.0)": {"num_eccentricity": 12, "eccentricity_range": (0.5, 4.0)},
}

fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), sharex=True, sharey=True)
for ax, (title, kwargs) in zip(axes, settings.items()):
    points = polar_points(stimulus, **kwargs)
    plot_centers(ax, points, f"{title}\n({len(points)} centers)")
fig.tight_layout()
```

The rings are centered on the point (0, 0) of the stimulus coordinates. If the midpoint of the stimulus is not at
(0, 0), or if `num_polar_angle` is not a multiple of four, a {py:class}`~prfmodel.fitters.GridAlignmentWarning` tells
you so and, where possible, suggests a better value:

```{code-cell} ipython3
points = polar_points(stimulus, num_polar_angle=10)
```

## Grid search over arbitrary points

The polar grid is one example of a grid search over a list of points. You can pass any points to
{py:func}`~prfmodel.fitters.grid_values_prf_points`, for example, to search only where you expect pRFs. Here, we keep
only the polar centers in the left half of the visual field, which might suit data from the right hemisphere.

```{code-cell} ipython3
from prfmodel.fitters import grid_values_prf_points

points = polar_points(stimulus, mu_extent=1.0)
left_points = points[points[:, 0] <= 0.0]  # Columns are x and y

left_values = grid_values_prf_points(stimulus, left_points, num_sigma=20)

fig, ax = plt.subplots(figsize=(4.5, 4.5))
plot_centers(ax, left_points, f"Left visual field ({len(left_points)} centers)")
```

Any array of shape `(num_points, 2)` works, with the columns `x` and `y`, for example, points of your own design or the
pRF centers of a previous fit. `left_values` can be passed to `GridFitter.fit` in the same way as before.

`grid_values_prf_points` is not limited to two dimensions. For a one-dimensional stimulus, such as the numerosity
stimulus included in the package, the points can be a flat list, and the parameter is called `mu`:

```{code-cell} ipython3
from prfmodel.examples import load_1d_prf_lognumerosity_stimulus

stimulus_1d = load_1d_prf_lognumerosity_stimulus()  # Log numerosities from log(1) to log(20)
values_1d = grid_values_prf_points(stimulus_1d, np.log([1, 2, 3, 5, 8, 13, 20]), num_sigma=5)
values_1d
```

For stimuli with three or more dimensions, pass the parameter names with the `names` argument.

+++

### Parameters that vary together

The tuple keys are a feature of the `GridFitter` itself, so you can also write them yourself and combine any
parameters, not only the pRF center. For example, if you expect pRF sizes to grow with eccentricity, you can tie
`sigma` to the eccentricity of each center and try only a few sizes around the expected one. Each row of the array is
then one candidate `(mu_x, mu_y, sigma)`:

```{code-cell} ipython3
points = polar_points(stimulus, mu_extent=1.0)
eccentricity = np.hypot(points[:, 0], points[:, 1])

# Three sizes per center: half, once, and twice the expected size
size_factors = np.array([0.5, 1.0, 2.0])
expected_sigma = 0.1 + 0.2 * eccentricity

candidates = np.column_stack(
    [
        np.repeat(points, len(size_factors), axis=0),
        np.outer(expected_sigma, size_factors).ravel(),
    ]
)

coupled_values = {("mu_x", "mu_y", "sigma"): candidates} | fixed_values

_, coupled_params = grid_fitter.fit(data=noisy_response, parameter_values=coupled_values, batch_size=1000)

print("Candidates:", len(candidates))
print("Median center error (deg):", np.median(center_error(coupled_params)).round(3))
```

This grid has far fewer candidates than the polar grid with 20 sizes per center, so the fit is faster. The price is
that it relies on the assumed relation between size and eccentricity: pRFs that do not follow it are fitted less
accurately.

+++

## Conclusion

In this tutorial, we compared two ways of choosing candidate pRF centers for the grid search:

- {py:func}`~prfmodel.fitters.grid_values_2d_prf` creates a **rectangular grid** by combining every `mu_x` value with
  every `mu_y` value.
- {py:func}`~prfmodel.fitters.grid_values_2d_prf_polar` creates a **polar grid** of centers on log-spaced rings around
  fixation, which places more candidates near fixation, where pRFs are small.

The polar grid is built from two functions that can also be used separately:
{py:func}`~prfmodel.fitters.polar_points` creates the centers, and {py:func}`~prfmodel.fitters.grid_values_prf_points`
turns any list of points, in any number of dimensions, into values for the grid search. Finally, the `GridFitter`
accepts tuple keys such as `("mu_x", "mu_y")` or `("mu_x", "mu_y", "sigma")`, whose values vary together instead of
being combined, so the grid search can try any set of candidates.
