# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Models show their configuration when printed or inspected, e.g., `CSFTuning(width_l=0.68, eps=1e-10)` instead of
  `<prfmodel.models.csf._csf.CSFTuning object at 0x...>`. The representation lists the constructor arguments of a
  model, and composite models list their submodels, so it shows which impulse, scaling, and regressor models a model
  uses. Evaluating the representation creates an equivalent model.
- Fitters, adapters, parameter transformations and constraints, `CorrelationLoss`, and fitting histories also show
  their configuration when printed, e.g., `ParameterConstraint(parameter_names=['sigma'], lower=0.0, upper=None,
  bound_fun=None, margin=None)`. Stimuli are shown with the shapes of their arrays and histories with the shapes of
  their metrics, so the output stays short.

#### Package

- `von_mises_density` computes the density of an (isotropic multivariate) von Mises distribution, the circular
  counterpart of `normal_density` for stimulus dimensions that wrap around, such as polar angle or motion direction.
  It uses the exponentially scaled Bessel function, so it does not overflow for large concentrations.
- `VonMises1DPRFTuning` tuning model for 1D circular stimulus grids in radians, with the parameters `mu` (preferred
  angle) and `kappa` (concentration). Unlike `Gaussian1DPRFTuning`, its profile wraps around at -pi and pi.
- `VonMises1DPRFModel` canonical pRF model that combines `VonMises1DPRFTuning` with the default impulse and scaling
  models, like `Gaussian1DPRFModel` does for the 1D Gaussian tuning.
- `GridFitter.fit` accepts a tuple of parameter names as a key of `parameter_values`, e.g.
  `{("mu_x", "mu_y"): points}`, with one row per candidate and one column per name. The parameters of a tuple key
  vary together instead of being crossed with each other, so the grid search can try any set of points.
- `GridFitter.fit` accepts a single value for a parameter, e.g. `{"baseline": 0.0}`.
- `grid_values_prf_points` creates grid search values for pRF centers at given points, together with values for
  `sigma`, for stimuli with any number of dimensions.
- `polar_points` creates pRF centers on log-spaced rings around (0, 0) of a 2D stimulus: dense near fixation and
  sparse in the periphery. Pass them to `grid_values_prf_points`.
- `grid_values_2d_prf_polar` combines `polar_points` and `grid_values_prf_points` in one call.
- `HRFLibraryImpulse` impulse model based on the 20 canonical hemodynamic response functions from GLMsingle (Prince
  et al., 2022). Its parameter `hrf_shape` is a continuous position in the library from 0 to 19: whole numbers
  select a library HRF, values in between interpolate between neighbouring HRFs with a Catmull-Rom spline. The best
  fitting library HRF can be found with a grid search together with the pRF parameters (`"hrf_shape":
  np.arange(20)`) and refined with stochastic gradient descent. During this refinement, `hrf_shape` is kept inside
  the library with `ParameterConstraint(["hrf_shape"], lower=0.0, upper=19.0, margin=0.001)`. The HRF library is
  bundled with the package under its BSD-3-Clause license.
- `ParameterConstraint` accepts a lower and an upper bound at the same time, instead of raising
  `NotImplementedError`. With both bounds, it maps the parameter onto the unbounded scale with a scaled logit and
  back with a scaled logistic function. Both bounds can be numbers or other parameters (dynamic bounds). As with a
  single bound, the bounds are open, so starting values on a bound raise an error by default. The new optional
  argument `margin` instead moves starting values on or close to a bound (e.g., grid search estimates at the edge of
  the grid) inside, by a fraction of the distance between the bounds. Constraints with a single bound are unchanged.
- `CorrelationLoss` has a new argument `pairwise` (default `False`). With `pairwise=True`, it compares every
  prediction with every target as a matrix product, which gives the same losses as the default without an
  intermediate array of shape `(num_predictions, num_targets, num_frames)`. With `True`, `y_true` must have shape
  `(1, num_targets, num_frames)` and `y_pred` shape `(num_predictions, 1, num_frames)`, or a `ShapeError` is raised.
  `pairwise` is included in `get_config`.
- Example dataset `numerosity-four-conditions` containing the volume response of a single subject to four numerosity
  conditions (`task="area"`, `"size"`, `"circ"`, and `"dens"`) and their average (`task="average"`, the default), with
  FreeSurfer surfaces and a voxel-to-vertex mapping to project results onto the surface (Mauro, 2026).

#### Tutorials and examples

- Tutorial showing how the HRF from the library affects the predicted response.
- Example using the HRF library to estimate the HRF for each vertex in fMRI data: a grid search selects the best
  fitting library HRF, and stochastic gradient descent refines it between the library HRFs.
- Example fitting a 1D pRF model to the `numerosity-four-conditions` dataset and projecting the results onto the
  surface.
- Tutorial on the grid search over polar and arbitrary pRF centers (`grid_values_2d_prf_polar`, `polar_points`,
  `grid_values_prf_points`, and tuple keys in `GridFitter.fit`).
- Tutorial on fitting models with stochastic gradient descent and parameter adapters (`ParameterTransform`,
  `ParameterConstraint`, and `Adapter`).
- Tutorial on fitting a von Mises pRF model (`VonMises1DPRFModel`) to a simulated rotating wedge stimulus, with a
  comparison to a Gaussian pRF for a pRF close to the edge of the angle range.

### Changed

- `GridFitter` uses `CorrelationLoss(pairwise=True, reduction="none")` by default, which needs much less memory, so
  larger values of `batch_size` fit on whole-brain data. The losses and best parameters are the same as before, up to
  floating-point rounding. If you pass a `CorrelationLoss` explicitly, set `pairwise=True` to get the same savings.
- `GridFitter` evaluates the grid with matrix products in full float32 precision. On recent NVIDIA GPUs, JAX and
  TensorFlow use reduced TF32 precision by default, which could change which grid candidate wins.
- `GridFitter.fit` raises a `ValueError` for empty parameter values and for values with more than one dimension
  under a single parameter name. Before, they failed later with a less clear error.
- The CSS pRF tutorial creates its model with `Gaussian2DCSSPRFModel` instead of building it from
  `CompressiveEncoder` and `Gaussian2DPRFModel`.
- `Adapter` accepts a single `ParameterTransform` or `ParameterConstraint` without wrapping it in a list, e.g.
  `Adapter(ParameterTransform(...))`. Before, this failed later with a confusing error during fitting.
- The optional `torch` dependency requires `torch>=2.14` on all platforms, as needed by the PyTorch backend on Apple
  MPS.
- Requesting `dtype="float64"` with the JAX backend raises a `ValueError` when JAX's 64-bit mode is not enabled.
  Before, JAX silently computed in float32 and returned float32 results. To use float64, set the environment variable
  `JAX_ENABLE_X64=true` before importing JAX, or call `jax.config.update("jax_enable_x64", True)` at startup.

### Fixed

- Figures in the documentation notebooks are rendered when the environment sets a headless matplotlib backend (e.g.,
  `MPLBACKEND=Agg`).
- `ParameterTransform` and `ParameterConstraint` work with dataframes when the PyTorch backend runs on an accelerator
  (e.g., Apple MPS). A `keras.ops` transformation such as `ops.log` returned a device tensor that pandas could not
  store (`TypeError: can't convert mps:0 device type tensor to numpy`). `ParameterTransform` now converts the result
  to NumPy, and `TensorFrame.to_dataframe` converts its tensors to NumPy as well.
- `ParameterTransform` computes the transformation of dataframe columns in the requested `dtype` (`SGDFitter`
  passes its own), instead of ignoring it. Before, float64 columns (the pandas default) failed on devices without
  float64 support, such as Apple MPS.
- Compiling the fitting step (`compile_step=True`) with the PyTorch backend works on Apple MPS. Inductor's layout
  optimization is disabled, because it failed when a fit recompiled the step for a batch of a different size
  (`TypeError: '>' not supported between instances of 'Node' and 'int'`, torch 2.15). On MPS, the number of buffers
  per fused kernel is also capped below Metal's limit of 31, which kernels could exceed
  (`number of constant buffers exceeds maximum supported (31)`).
- `LeastSquaresFitter` works with the PyTorch backend on Apple MPS when a unit predicts a tiny but non-zero response
  (e.g., a narrow pRF just outside the stimulus aperture). The singular value decomposition on MPS (torch >= 2.14)
  failed to converge for such units (`linalg.svd: The algorithm failed to converge`), so it is now computed on the
  CPU when the tensors are on MPS.
- `GridFitter` and `SGDFitter` compute their default loss in the `dtype` of the fitter. Before, the default loss
  (`CorrelationLoss` and `MeanSquaredError`) had no dtype and computed in `keras.config.floatx()` (float32 by
  default), so a fit with `dtype="float64"` compared predictions and data in float32. A loss passed explicitly keeps
  its own dtype: create it with `dtype="float64"` for a float64 fit.

## [0.2.0] - 2026-11-03

### Added

- Example dataset `7t-ncsf-visual` containing the surface response of a single subject to a contrast sensitivity
  stimulus (`task="csf"`, with `"odd"` and `"even"` splits for cross-validation) and to a moving bar stimulus
  (`task="prf"`), on the HCP fs_LR 59k mesh, with Benson et al. (2014) template visual areas, polar angle,
  eccentricity, and pRF size (Roelofzen et al., 2025). Its contrast sensitivity stimulus ships with the package.
- `load_dataset` no longer requires a `split` for datasets that have a default split; `describe_dataset`
  reports the default split

### Changed

- `plot_csf_stimulus_design` labels its y-axis "Contrast (%)" instead of "Contrast".

### Fixed

- `CSFTuning` and `CSFModel` no longer produce NaN predictions or NaN gradients in float32 for high contrasts, low
  contrast sensitivities, or steep `slope_crf`. The Naka-Rushton contrast response function is now evaluated in the
  log domain as a sigmoid, and `CSFTuning` no longer computes the contrast sensitivity itself, only its logarithm.
  Predictions that were finite before are unchanged up to floating-point rounding, except for blank frames (see
  below). The `eps` of `CSFTuning` now bounds the sensitivity, as in `predict_contrast_response`.
- `predict_contrast_response` evaluates the Naka-Rushton contrast response function in the same way. Its `eps` now
  bounds the sensitivity instead of the threshold `100 / sensitivity`, which changes results only for sensitivities
  below `eps` or above `100 / eps`.
- Blank frames respond with exactly zero in `predict_contrast_response`, `CSFTuning`, and `CSFModel`, instead of
  `eps^q / (eps^q + Q^q)`, which is far from zero for a shallow `slope_crf`. In `CSFTuning` and `CSFModel`, blank
  frames can have zero spatial frequency (as well as zero contrast) without making the gradients NaN.
- `plot_csf_stimulus_design` draws each spatial frequency at the frames that show it, instead of at consecutive
  frames from the first one, which was wrong when a frequency is shown in more than one block.
- `plot_csf_stimulus_design` and `plot_csf_stimulus_curve` leave out blank frames, which `plot_csf_stimulus_curve`
  divided by, and `plot_csf_stimulus_curve` draws the curve in order of spatial frequency instead of in frame order.
- The documentation of `predict_contrast_response` stated the Naka-Rushton threshold as `Q = 1 / S(f)` instead of
  `Q = 100 / S(f)`.
- The documentation now states that CSF models expect contrast as Michelson contrast in percent (0 to 100), on
  `CSFStimulus`, `predict_contrast_response`, `CSFTuning`, and in the CSF tutorial. The examples of `CSFStimulus` and
  `CSFModel` used contrast as a fraction, and the tutorial gave the contrast unit as cycles per degree.

## [0.1.0] - 2026-10-26

### Changed

- **Breaking:** `PRFStimulus`, `CSFStimulus`, and `PRFStimulus.create_2d_bar_stimulus` have a new required keyword-only
  argument `frame_duration`: the duration of one design frame in seconds (e.g., the TR). `PRFStimulusTensors` and
  `CSFStimulusTensors` have a matching `frame_duration` field.
- **Breaking:** The `resolution` of impulse models (`TwoGammaImpulse`, `DerivativeTwoGammaImpulse`,
  `ShiftedGammaImpulse`, `SustainedImpulse`, `TransientImpulse`, and subclasses of `BaseImpulse`) defaults to `None`
  instead of `1.0`, and `BaseImpulse.resolution` can return `None`.
  - Inside a canonical model, an impulse model without a `resolution` is sampled at the `frame_duration` of the
    stimulus. Used on its own, it is sampled every second (`prfmodel.impulse.base.DEFAULT_RESOLUTION`).
  - Previously, impulse responses were sampled every second regardless of the stimulus. Predictions of canonical
    models with a default impulse model therefore change for every frame duration other than one second.
  - An explicit `resolution` is never overridden. If it differs from the `frame_duration` of the stimulus, canonical
    models and the `GridFitter`, `LeastSquaresFitter`, and `SGDFitter` constructors issue a
    `ResolutionMismatchWarning`, which is now defined in `prfmodel.exceptions`.
  - To migrate, pass the frame duration to the stimulus and drop a manually set `resolution`:

    ```python
    # 0.0.1
    stimulus = PRFStimulus(design=design, grid=grid)
    model = Gaussian2DPRFModel(impulse_model=DerivativeTwoGammaImpulse(resolution=TR))

    # 0.1.0
    stimulus = PRFStimulus(design=design, grid=grid, frame_duration=TR)
    model = Gaussian2DPRFModel()
    ```

- **Breaking:** `GridFitter.fit`, `LeastSquaresFitter.fit`, and `SGDFitter.fit` raise a `ShapeError` if `data` does not
  have the shape `(num_units, num_frames)`, with one row per unit in the parameters and one column per frame of the
  model prediction.
- **Breaking:** The fitters raise a `ValueError` for unknown parameter names and suggest the closest valid name. This
  applies to the keys of `parameter_values` in `GridFitter.fit`, to `slope_name` in `LeastSquaresFitter.fit`, and to
  `fixed_parameters` in `SGDFitter.fit`. Previously, unknown names were ignored.
- **Breaking:** The fitters exclude units whose time series is constant or contains NaN or infinite values and issue an
  `InvalidUnitsWarning`. The estimated parameters and losses of these units are NaN.
- **Breaking:** The values in `SGDHistory.history` are Python floats instead of backend tensors once `SGDFitter.fit`
  returns.
- **Breaking:** Importing `prfmodel` raises an `ImportError` if Keras is configured with a backend other than JAX,
  TensorFlow, or PyTorch, or if the configured backend is not installed. The error explains how to select or install a
  supported backend.

### Removed

- **Breaking:** The `gain` parameter of `CompressiveEncoder` and `Gaussian2DCSSPRFModel`, and the `gain` argument of
  `init_css_from_gaussian`. The gain traded off exactly against the `amplitude` of the scaling model, so it could not be
  identified in a fit; the CSS gain of Kay et al. (2013) is now the `amplitude` of the scaling model.
  - To migrate, remove `gain` from parameter data frames, `fixed_parameters`, and grid `parameter_values`. With the
    default `BaselineAmplitude` scaling model, a prediction from 0.0.1 is reproduced with `amplitude` set to
    `gain * amplitude`.

[unreleased]: https://github.com/popylar-org/prfmodel/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/popylar-org/prfmodel/releases/tag/v0.2.0
[0.1.0]: https://github.com/popylar-org/prfmodel/releases/tag/v0.1.0
