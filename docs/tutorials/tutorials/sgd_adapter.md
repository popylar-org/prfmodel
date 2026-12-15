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

# How to fit models with stochastic gradient descent and parameter adapters

+++

**Author**: Blazej M. Baczkowski (b.baczkowski@esciencecenter.nl)

**Difficulty**: Intermediate

+++

This tutorial explains how to fit population receptive field (pRF) models with stochastic gradient descent (SGD)
using an {py:class}`~prfmodel.fitters.adapter.Adapter`. Adapters let the optimizer estimate parameters on a different scale from the one the model uses. This can be used to enforce constraints during fitting -- for example, keeping the pRF size parameter `sigma` positive or ensuring one parameter stays above another.

+++

## Why do we need adapters?

SGD updates parameters by taking small steps along the gradient of the loss. Nothing stops such a step from moving a
parameter to any real number. Many pRF parameters, however, only make sense in a restricted range:

- The pRF size `sigma` must be positive.
- The compression exponent `n` of the compressive spatial summation (CSS) model must be positive.
- In the Difference of Gaussians (DoG) model, the surround should be larger than the center
  (`sigma_surround > sigma_center`).

If a step does leave the valid range, the fit breaks rather than just getting worse. For example, at `sigma = 0` the
Gaussian divides by zero, so the predictions become `inf` or `NaN`. The loss is then `NaN`, and so are its gradients.
Because the next step is computed from these gradients, the parameters become `NaN` too, and the fit cannot recover.
Often this happens without an error message: the loss simply stops being a number. A negative `sigma` fails more
quietly: the Gaussian only uses `sigma` squared, so the predictions look fine, but the estimate has the wrong sign
and is no longer a meaningful pRF size.

An adapter solves this by *transforming* between two scales:

- The **constrained (model) scale** is the scale the model works with (e.g., `sigma = 1.35`).
- The **unconstrained (optimizer) scale** is an unbounded scale the optimizer works with (e.g., `log(sigma) = 0.30`).

The adapter has two directions:

1. `transform` maps the model scale onto the optimizer scale. The {py:class}`~prfmodel.fitters.SGDFitter` applies
   it once, to the starting values.
2. `inverse` maps the optimizer scale back onto the model scale. The fitter applies it *before every model
   prediction* and to the final estimates.

Because the model only ever sees parameters that went through `inverse`, it never receives an invalid value, whatever
the optimizer proposes (but see the note on very small values in {ref}`constraining-parameters`). For example, with
a log-transform the optimizer may move `log(sigma)` to $-3$, but the model sees $e^{-3} \approx 0.05$. That is small
but still positive, so the predictions, loss and gradients stay finite. Without the adapter, the same step could
have pushed `sigma` to zero or below. The estimates returned by the fitter are always on the model
scale, so you never have to undo the transformation yourself.

Why the logarithm? It stretches the positive numbers out over all real numbers: values close to zero become large
negative numbers (e.g., $\log(0.001) \approx -6.9$), and large values become large positive numbers
(e.g., $\log(100) \approx 4.6$). Zero itself is never reached, however far the optimizer moves. On the log scale, the
optimizer can therefore step in any direction without ever producing a negative value. The same idea is used for
bounds: to keep a parameter above a bound, the optimizer works on the logarithm of the *difference* between the
parameter and the bound, which must be positive (see {ref}`constraining-parameters`).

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

## Simulating data

We load an example stimulus of a bar moving through a two-dimensional visual field and simulate the response of a
Gaussian 2D pRF model. See the {doc}`CSS tutorial <css_prf_simulated>` for a more detailed explanation of the
stimulus and the model parameters.

```{code-cell} ipython3
from prfmodel.examples import load_2d_prf_bar_stimulus
from prfmodel.models.prf import Gaussian2DPRFModel

stimulus = load_2d_prf_bar_stimulus()

prf_model = Gaussian2DPRFModel()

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

simulated_response = prf_model(stimulus, true_params)
```

## Finding starting values

SGD finetunes parameters starting from initial values, so it works best when these are already reasonable. We
follow the recommended workflow: a grid search for the pRF center and size, followed by least squares for `baseline`
and `amplitude`.

```{code-cell} ipython3
from prfmodel.fitters import GridFitter, LeastSquaresFitter, grid_values_2d_prf

param_ranges = grid_values_2d_prf(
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

grid_fitter = GridFitter(model=prf_model, stimulus=stimulus, compile_step=True)

_, grid_params = grid_fitter.fit(data=simulated_response, parameter_values=param_ranges, batch_size=20)

ls_fitter = LeastSquaresFitter(model=prf_model, stimulus=stimulus)

_, init_params = ls_fitter.fit(
    data=simulated_response,
    parameters=grid_params,
    slope_name="amplitude",
    intercept_name="baseline",
)
init_params
```

## Creating an adapter with a log-transform

The simplest way to keep `sigma` positive is to optimize it on the log scale. We describe this transformation with a
{py:class}`~prfmodel.fitters.adapter.ParameterTransform`, which takes the names of the parameters to transform, the
transform function, and its inverse. We then wrap it in an {py:class}`~prfmodel.fitters.adapter.Adapter`. Its
`transforms` argument takes a list of transformations, which are applied in order. Here, the list holds only one
transformation; a single transformation can also be passed on its own, without the list.

```{code-cell} ipython3
from keras import ops
from prfmodel.fitters.adapter import Adapter, ParameterTransform

log_adapter = Adapter(
    transforms=[
        ParameterTransform(["sigma"], transform_fun=ops.log, inverse_fun=ops.exp),
    ]
)
```

```{note}
Use functions from `keras.ops` (e.g., `ops.log` and `ops.exp`) rather than NumPy functions. During SGD the
parameters are backend tensors whose gradients must be tracked through the transformation, which NumPy functions
cannot do.
```

To see what the adapter does, we can apply it to our starting values ourselves. `transform` moves `sigma` onto the
log scale, and `inverse` maps it back. The adapter changes only the specified parameter -- in this case, `sigma` -- and leaves all other columns unchanged. We therefore only compare `sigma` across the three steps:

```{code-cell} ipython3
params_optimizer_scale = log_adapter.transform(init_params)
params_natural_scale = log_adapter.inverse(params_optimizer_scale)

pd.DataFrame(
    {
        "sigma (start)": init_params["sigma"],
        "sigma (after transform)": params_optimizer_scale["sigma"],
        "sigma (after inverse)": params_natural_scale["sigma"],
    }
)
```

The transformed value is the logarithm of the starting value, and the inverse recovers the starting value.

## Fitting with the adapter

We pass the adapter to the {py:class}`~prfmodel.fitters.SGDFitter`. Everything else works as without an adapter: the
fitter applies `transform` to the starting values and `inverse` before every prediction.

```{code-cell} ipython3
from prfmodel.fitters import SGDFitter

sgd_fitter = SGDFitter(
    model=prf_model,
    stimulus=stimulus,
    adapter=log_adapter,
    compile_step=True,  # Setting 'compile_step=True' speeds up the fitting
)

_, sgd_params = sgd_fitter.fit(
    data=simulated_response,
    init_parameters=init_params,
    fixed_parameters=["weight_deriv"],
)
sgd_params
```

The returned estimates are on the model scale: `sigma` is close to the true value of 1.35 and not its logarithm.
We can plot the predicted model response and see that it closely aligns with the simulated response.

```{code-cell} ipython3
from prfmodel.plotting import plot_observed_predicted

sgd_pred_response = prf_model(stimulus, sgd_params)

plot_observed_predicted(simulated_response[0], {"Predicted (SGD)": sgd_pred_response[0]}, observed_label="True");
```

```{note}
The learning rate applies to the optimizer scale: on the log scale, a step of a given size changes `sigma` by the same
percentage, whether `sigma` is 0.5 or 5, rather than by the same absolute amount.
```

+++

(constraining-parameters)=
## Constraining parameters to a bound

A log transform keeps a parameter positive. To constrain it relative to another value, use a {py:class}`~prfmodel.fitters.adapter.ParameterConstraint`. Given a lower bound $L$, the optimizer works with an unconstrained value $u$, which is mapped to $x = e^u + L$. This ensures the model always receives a value greater than $L$.

A lower bound of exactly zero can still be reached numerically when the optimizer moves far into negative values,
because the exponential then rounds to zero. For a parameter that the model divides by, such as `sigma`, a small
positive bound is therefore safer. Here, we keep `sigma` above 0.1 degrees of visual angle.

```{code-cell} ipython3
from prfmodel.fitters.adapter import ParameterConstraint

constraint_adapter = Adapter(
    transforms=[
        ParameterConstraint(["sigma"], lower=0.1),
    ]
)

pd.DataFrame(
    {
        "sigma (start)": init_params["sigma"],
        "sigma (after transform)": constraint_adapter.transform(init_params)["sigma"],
    }
)
```

The transformed value is $\log(\sigma - 0.1)$.

The constraint maps *any* value on the optimizer scale back into the allowed range. This is what makes the bound hold
during fitting, no matter where the optimizer moves:

```{code-cell} ipython3
anywhere = pd.DataFrame({"sigma": [-50.0, -1.0, 0.0, 1.0]})
constraint_adapter.inverse(anywhere)
```

No value ends up below 0.1. The first value, $-50$, is so far out that $e^{-50}$ is too small to change 0.1 in
floating-point precision, so it lands exactly on the bound. This is why a bound of exactly zero is risky for
parameters the model divides by.

The bound is *open*: starting values must lie strictly inside it. A starting value on or beyond the bound has no
counterpart on the optimizer scale, and `transform` raises an error:

```{code-cell} ipython3
try:
    constraint_adapter.transform(pd.DataFrame({"sigma": [0.1]}))
except ValueError as error:
    print(error)
```

We fit the model with the constraint just like before.

```{code-cell} ipython3
sgd_fitter = SGDFitter(
    model=prf_model,
    stimulus=stimulus,
    adapter=constraint_adapter,
    compile_step=True,
)

_, sgd_params_constrained = sgd_fitter.fit(
    data=simulated_response,
    init_parameters=init_params,
    fixed_parameters=["weight_deriv"],
)
sgd_params_constrained
```

`ParameterConstraint` also accepts an `upper` bound, or both a `lower` and an `upper` bound at the same time. With
both bounds, the optimizer works on the logit scale, and a scaled logistic function maps every value back to a value
between the bounds. The bounds are open: starting values on a bound raise an error. If your starting values can lie
on a bound, for example, because they come from a grid search whose grid includes the bounds, set `margin` to move
them slightly inside, by a fraction of the distance between the bounds:

```python
ParameterConstraint(["p"], lower=0.0, upper=1.0, margin=0.001)
```

+++

## Bounding a parameter by another parameter

A bound can also be another parameter. We pass its *name* instead of a number. In the DoG model, for example, we can
keep the surround larger than the center by bounding `sigma_surround` from below by `sigma_center`. Because the
bound is read from the current parameter values, it moves along with `sigma_center` during fitting.

At the same time, we want `sigma_center` itself to stay positive. An adapter can combine several transformations.
Here, **the order matters**: `transform` applies the transformations in the order of the list and `inverse` applies
them in reverse. The constraint must therefore come *before* the log-transform of its bound. That way, the
constraint always sees `sigma_center` on the model scale: during `transform`, `sigma_center` has not been
log-transformed yet, and during `inverse`, it has already been transformed back.

```{code-cell} ipython3
dog_adapter = Adapter(
    transforms=[
        # 1. sigma_surround > sigma_center (must come before the transform of sigma_center)
        ParameterConstraint(["sigma_surround"], lower="sigma_center"),
        # 2. sigma_center > 0 and amplitude_surround > 0
        ParameterTransform(["sigma_center", "amplitude_surround"], transform_fun=ops.log, inverse_fun=ops.exp),
    ]
)

dog_params = pd.DataFrame(
    {
        "sigma_center": [1.0, 2.0],
        "sigma_surround": [5.0, 2.5],
        "amplitude_surround": [0.1, 0.2],
    }
)

dog_params_optimizer_scale = dog_adapter.transform(dog_params)
dog_params_optimizer_scale
```

The values in this table are what the optimizer works with, not the model parameters. Note that the column keeps the
name `sigma_surround`, but on the optimizer scale it no longer holds the surround size. Instead, the optimizer
adjusts the logarithm of the *difference* between surround and center:

$$u = \log(\sigma_\text{surround} - \sigma_\text{center}).$$

The requirement that the surround is larger than the center is the same as requiring that this difference is
positive. The optimizer can move $u$ to any real number, and before every prediction the adapter turns it back into a
surround size:

$$\sigma_\text{surround} = e^{u} + \sigma_\text{center}.$$

Because $e^{u}$ is always positive, the model always receives a surround larger than the center. For example, in the
second row, the difference is $2.5 - 2.0 = 0.5$, so the optimizer stores $u = \log(0.5) \approx -0.69$. The negative
value does not mean that the surround is smaller than the center; it only means that the difference is smaller than
1. Mapping back gives $e^{-0.69} + 2.0 = 2.5$. The fitter always returns the surround size, not the difference.

Mapping back recovers the original values:

```{code-cell} ipython3
dog_adapter.inverse(dog_params_optimizer_scale)
```

This adapter can be passed to an `SGDFitter` with a {py:class}`~prfmodel.models.prf.DoG2DPRFModel`. The
{doc}`DoG tutorial <diff_gaussians_prf_simulated>` shows how to fit a DoG model with SGD and an adapter (there, the
adapter only keeps `amplitude_surround` positive).

```{note}
A parameter used as a bound does not have to be a model parameter. If it is not, it must still be a column in the
starting values, and the fitter keeps it fixed at its starting value. You can list all parameters an adapter needs
with its `parameter_names` property, for example `dog_adapter.parameter_names`.
```

### Transforming the bound

Sometimes "larger than the other parameter" is not quite the constraint we want. We might, for example, want the
surround to be clearly larger than the center, say at least 1.5 times its size. For this, `ParameterConstraint`
accepts a `bound_fun`. This function is applied to the *bound*, not to the constrained parameter, before the
constraint is enforced. With `lower="sigma_center"` and `bound_fun=lambda bound: 1.5 * bound`, the constraint becomes

$$\sigma_\text{surround} > 1.5 \, \sigma_\text{center}.$$

```{code-cell} ipython3
dog_ratio_adapter = Adapter(
    transforms=[
        # 1. sigma_surround > 1.5 * sigma_center
        ParameterConstraint(["sigma_surround"], lower="sigma_center", bound_fun=lambda bound: 1.5 * bound),
        # 2. sigma_center > 0 and amplitude_surround > 0
        ParameterTransform(["sigma_center", "amplitude_surround"], transform_fun=ops.log, inverse_fun=ops.exp),
    ]
)

dog_ratio_params = pd.DataFrame(
    {
        "sigma_center": [1.0, 2.0],
        "sigma_surround": [5.0, 4.0],
        "amplitude_surround": [0.1, 0.2],
    }
)

dog_ratio_params_optimizer_scale = dog_ratio_adapter.transform(dog_ratio_params)
dog_ratio_params_optimizer_scale
```

The optimizer now works with the logarithm of the difference between the surround and the *transformed* bound,
$u = \log(\sigma_\text{surround} - 1.5 \, \sigma_\text{center})$, and the adapter maps it back with
$\sigma_\text{surround} = e^{u} + 1.5 \, \sigma_\text{center}$. In the second row, for example, the difference is
$4.0 - 1.5 \cdot 2.0 = 1.0$, so the optimizer stores $u = \log(1.0) = 0$. Mapping back recovers the original values:

```{code-cell} ipython3
dog_ratio_adapter.inverse(dog_ratio_params_optimizer_scale)
```

The starting values must satisfy the transformed constraint. With the starting values of the previous example, the
second row ($\sigma_\text{surround} = 2.5$) is larger than the center, but not 1.5 times larger, so `transform` would
raise an error. As with the transformation functions, use `keras.ops` for anything beyond simple arithmetic in
`bound_fun`, because it is applied to tensors during SGD.

+++

(custom-transformation)=
## Writing a custom transformation

`ParameterTransform` accepts any pair of functions that are each other's inverse. For example, a parameter that must
lie between 0 and 1 can be optimized on the logit scale and mapped back with the sigmoid function, which maps any
real number into $(0, 1)$. (`ParameterConstraint(["p"], lower=0.0, upper=1.0)` does the same; here we write the pair
of functions ourselves to show how a custom transformation works.)

```{code-cell} ipython3
def logit(x):
    return ops.log(x) - ops.log1p(-x)


unit_interval_adapter = Adapter(
    transforms=[
        ParameterTransform(["p"], transform_fun=logit, inverse_fun=ops.sigmoid),
    ]
)

p_params = pd.DataFrame({"p": [0.1, 0.5, 0.9]})
p_params_optimizer_scale = unit_interval_adapter.transform(p_params)
p_params_optimizer_scale
```

```{code-cell} ipython3
unit_interval_adapter.inverse(p_params_optimizer_scale)
```

## Conclusion

In this tutorial, we showed how to use adapters to fit pRF models with SGD while keeping parameters in a valid range:

- A {py:class}`~prfmodel.fitters.adapter.ParameterTransform` with `ops.log` and `ops.exp` keeps a parameter positive.
- A {py:class}`~prfmodel.fitters.adapter.ParameterConstraint` keeps a parameter above, below or between fixed values
  or other parameters, optionally transformed with `bound_fun`. Starting values must lie strictly inside the bounds;
  with two bounds, `margin` moves starting values on a bound slightly inside.
- An {py:class}`~prfmodel.fitters.adapter.Adapter` combines several transformations. When a constraint is bounded by
  another parameter, place it before any transformation of that parameter.
- Transformation functions should come from `keras.ops` so that gradients can be tracked.
- The estimates returned by the {py:class}`~prfmodel.fitters.SGDFitter` are always on the model scale.
