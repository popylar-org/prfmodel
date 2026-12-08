---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.18.1
kernelspec:
  display_name: prfmodel (3.12.3.final.0)
  language: python
  name: python3
mystnb:
  # Fitting the cross-validation folds takes longer than the default limit of 500 seconds per cell
  execution_timeout: 3600
---

# Fitting a 1D population receptive field model to fMRI data from movie watching

+++

**Author**: TODO

**Difficulty**: Advanced

+++

```{note}
This example is a draft. The dataset is not yet available through {py:func}`prfmodel.examples.load_dataset`, so the
files are loaded directly from the prfmodel data directory. Open points are marked with **TODO**.
```

This example shows how to map the frequency tuning of human auditory cortex with a one-dimensional population receptive
field (pRF) model. It follows the analysis of Hedger and Knapen (2021), who estimated the tonotopic organization of
auditory cortex from fMRI data that the Human Connectome Project (HCP) recorded while subjects watched movies. Unlike a
classic tonotopy experiment, the stimulus is not a controlled sequence of tones but the soundtrack of the movies:
speech, music, and noise.

In the visual domain, a pRF is a region of the visual field (see [the example on population receptive fields](prf_2d_fmri_visual.md)).
Here, the pRF is a range of sound frequencies: it describes which frequencies drive the response of a location on the
cortical surface (a vertex). We describe it with a Gaussian over **log frequency**. This follows the organization of
the auditory system, which represents frequency roughly logarithmically: the step from 250 Hz to 500 Hz (one octave)
is about as distinct as the step from 2 kHz to 4 kHz. On a log axis, a Gaussian has the same width in octaves wherever
its center lies.

The example has five parts:

1. We load the responses to four movie runs, averaged across 174 HCP participants, and the spectrograms of the
   soundtracks.
2. We turn the spectrograms into a pRF stimulus and process the model predictions in the same way as the responses.
3. We fit a compressive spatial summation (CSS) pRF model with {py:class}`~prfmodel.models.prf.Gaussian1DCSSPRFModel`
   to vertices in auditory cortex. We fit it four times, each time leaving out one run to evaluate the fit
   (leave-one-run-out cross-validation).
4. We combine the four fits and convert the parameters into preferred frequency and tuning width.
5. We project the parameters onto the cortical surface.

+++

Because prfmodel uses Keras for model fitting, we need to make sure that a backend is installed before we begin.
In this example, we use the TensorFlow backend.

```{code-cell} ipython3
import os
from importlib.util import find_spec

import numpy as np
import pandas as pd

# Set keras backend to 'tensorflow' (this is normally the default)
os.environ["KERAS_BACKEND"] = "tensorflow"
# Print parameter DataFrames with three decimals
pd.set_option("display.precision", 3)

if find_spec("tensorflow") is None:
    msg = 'Could not find the tensorflow package. Please install it with: pip install "prfmodel[tensorflow]"'
    raise ImportError(msg)
```

## Loading the data

### The experiment

The participants watched four movies in the 7T scanner, one movie per run, with a repetition time (TR) of 1 second.
Each movie consists of short film clips, separated by rest periods of 20 seconds without sound. All four movies end
with the same validation sequence of 83 seconds, followed by a final rest period. Like Hedger and Knapen (2021), we
leave out these last 103 seconds of each run, so that every run contains only unique content.

We use the responses of the HCP subject `999999`, which are the responses averaged across all 174 participants. The
participants watched one of two slightly different versions of the movies, depending on whether they were scanned
before or after 21 August 2014. The sound is the same in both versions, so one spectrogram per movie describes what all
participants heard. The spectrograms were computed from the second version of the movies.

```{code-cell} ipython3
TR = 1.0  # In seconds
NUM_RUNS = 4
NUM_TEST_CLIP_FRAMES = 103  # The validation sequence and the final rest period at the end of each run
SUBJECT = "999999"
```

The files are stored in the folder `auditory` of the prfmodel data directory, which
{py:func}`~prfmodel.examples.get_data_dir` returns. The responses are in the subfolder `subjects` and the spectrograms in
the subfolder `spectrograms`.

TODO: Replace the paths with {py:func}`prfmodel.examples.load_dataset` once the dataset is published.

```{code-cell} ipython3
from prfmodel.examples import get_data_dir

DATA_DIR = get_data_dir() / "auditory"
```

### Loading the responses

The responses are stored in the CIFTI format of the HCP, one file per run. A CIFTI file combines the cortical surfaces
of both hemispheres with subcortical volumes in a single list of *grayordinates*. The file names describe the
preprocessing: The time courses were preprocessed with the HCP pipelines, including ICA-FIX denoising
(`hp2000_clean`), then high-pass filtered with a Savitzky–Golay filter (`sg`) and converted to percent signal change
(`psc`).

We only need the cortical surfaces. We load each run with {py:mod}`nibabel` and place the responses of the left and the
right cortex on the 59,292 vertices of each hemisphere of the HCP fs_LR 59k surface. About 54,200 vertices of each
hemisphere have data; the vertices on the medial wall have no data in the CIFTI file and stay zero.

```{code-cell} ipython3
from pathlib import Path

import nibabel as nib

CORTEX_STRUCTURES = ("CIFTI_STRUCTURE_CORTEX_LEFT", "CIFTI_STRUCTURE_CORTEX_RIGHT")


def load_cifti_cortex(path: Path) -> np.ndarray:
    """Load the cortical surface responses of a CIFTI file with shape (num_vertices, num_frames), left hemisphere first."""
    image = nib.load(path)
    data = image.get_fdata(dtype=np.float32)  # (num_frames, num_grayordinates)
    brain_models = image.header.get_axis(1)

    hemispheres = {}
    for structure, grayordinates, model in brain_models.iter_structures():
        if structure in CORTEX_STRUCTURES:
            surface = np.zeros((model.nvertices[structure], data.shape[0]), dtype=np.float32)
            surface[model.vertex] = data[:, grayordinates].T
            hemispheres[structure] = surface

    return np.concatenate([hemispheres[structure] for structure in CORTEX_STRUCTURES])


response_files = [
    DATA_DIR / "subjects" / SUBJECT / f"tfMRI_MOVIE{run}_7T_AP_Atlas_1.6mm_MSMAll_hp2000_clean.dtseries_sg_psc.nii"
    for run in range(1, NUM_RUNS + 1)
]

# Remove the validation sequence and the final rest period at the end of each run
responses = [load_cifti_cortex(path)[:, :-NUM_TEST_CLIP_FRAMES] for path in response_files]
run_lengths = [response.shape[1] for response in responses]

print(responses[0].shape, run_lengths)
```

Each response has one row per vertex and one column per time frame. Without the last 103 seconds, the runs have
between 798 and 818 time frames.

### Loading the spectrograms

The stimulus is the soundtrack of each movie, described by its spectrogram: the power of the sound at each frequency
over time. The spectrograms are stored in HDF5 files, one per movie, which we read with {py:mod}`h5py`. They are
already averaged within each TR, so they have one column per time frame, like the responses. Each file contains:

- `frequencies`: The frequencies of the spectrogram (in Hz).
- `design_matrix_raw`: The spectrogram of the whole run with shape `(num_frequencies, num_frames)`.
- `design_matrix_trimmed`: The same spectrogram without the last 103 seconds of the run.
- `design_matrix_scaled`: The trimmed spectrogram, normalized as described below.

We load the trimmed spectrograms and normalize them ourselves below. We transpose them, so that time frames come first,
as in the stimulus design. The folder also contains the file `folds.h5` with the scaled spectrograms already combined
into the four cross-validation folds; we create these folds ourselves.

```{code-cell} ipython3
import h5py

spectrograms = []
for run in range(1, NUM_RUNS + 1):
    spectrogram_file = next((DATA_DIR / "spectrograms").glob(f"7T_MOVIE{run}_*.h5"))
    with h5py.File(spectrogram_file, "r") as file:
        frequencies = file["frequencies"][:]
        spectrograms.append(file["design_matrix_trimmed"][:].T)

assert [spectrogram.shape[0] for spectrogram in spectrograms] == run_lengths

spectrograms[0].shape  # (num_frames, num_frequencies)
```

## Defining the stimulus

### The frequency axis

The spectrograms describe the power spectral density of the soundtrack at 513 frequencies from 0 Hz to 22,050 Hz, spaced
43 Hz apart. We define the pRF on the natural logarithm of frequency. The logarithm of 0 Hz is undefined, so we leave
out this frequency and keep all others. Like Hedger and Knapen (2021), we only consider preferred frequencies between
88 Hz and 8 kHz when we fit the model.

```{code-cell} ipython3
MIN_PREFERRED_FREQUENCY = 88.0  # In Hz
MAX_PREFERRED_FREQUENCY = 8000.0  # In Hz

keep_frequencies = frequencies > 0
frequencies = frequencies[keep_frequencies]
log_frequencies = np.log(frequencies)

frequencies.size
```

### Normalizing the spectrograms

Low frequencies carry much more power than high frequencies in natural sounds, and some movies are much louder than
others. To keep the loud frequencies and movies from dominating the model predictions, we divide each frequency of each
run by its standard deviation over time, as Hedger and Knapen (2021) did.

```{code-cell} ipython3
designs = []
for spectrogram in spectrograms:
    design = spectrogram[:, keep_frequencies]
    designs.append(design / design.std(axis=0, keepdims=True))
```

### Creating the stimulus objects

A {py:class}`~prfmodel.stimuli.PRFStimulus` combines a design with the coordinates of its columns, here the log
frequencies. For model fitting, we concatenate the runs that we fit to, so we write a small function that creates the
stimulus for a list of runs.

```{code-cell} ipython3
from prfmodel.stimuli import PRFStimulus


def make_stimulus(runs: list[int]) -> PRFStimulus:
    """Create the stimulus of one or more runs (concatenated in time)."""
    return PRFStimulus(
        design=np.concatenate([designs[run] for run in runs]),
        grid=log_frequencies[:, np.newaxis],
        frame_duration=TR,
        dimension_labels=["log_frequency"],
    )


print(make_stimulus([0]))
```

We plot the first five minutes of the first run, with the frequency axis in Hz on a log scale.

```{code-cell} ipython3
import matplotlib.pyplot as plt

num_plot_frames = 300

fig, ax = plt.subplots(figsize=(10, 3.5), layout="constrained")
mesh = ax.pcolormesh(
    np.arange(num_plot_frames), frequencies, designs[0][:num_plot_frames].T, shading="nearest", cmap="magma"
)
ax.set(yscale="log", xlabel="Time frame (in TR)", ylabel="Frequency (Hz)", title="Stimulus design (run 1)")
fig.colorbar(mesh, ax=ax, label="Normalized power")
plt.show()
```

The dark vertical bands are silent time frames, which have zero power at every frequency. They are the rest periods of
20 seconds between the film clips of each movie, about one in ten time frames.

## Selecting vertices in auditory cortex

Fitting all 118,584 vertices takes a long time without a graphics processing unit (GPU). To keep this example short,
we only fit the vertices of early auditory cortex in the left hemisphere. We select them with the multi-modal
parcellation (MMP) atlas of Glasser et al. (2016). It comes with the HCP surface meshes in the `hcp-999999-surface`
dataset, which we also use to show the results on the cortical surface.

```{code-cell} ipython3
from prfmodel.examples import load_dataset

surface = load_dataset("hcp-999999-surface", surface_type="flat")

atlas_labels = np.concatenate([surface.atlas["left"], surface.atlas["right"]])
assert atlas_labels.size == responses[0].shape[0]
```

We use the primary auditory cortex (A1) and the belt areas around it, which together contain the main tonotopic
gradient. Hedger and Knapen (2021) also analyzed the auditory association areas around them (RI, A4, A5, and TA2) and
both hemispheres. To fit these as well, add their labels to `AUDITORY_ROIS` (RI: 104, A4: 175, A5: 125, TA2: 107) and
set `HEMISPHERES` to `("left", "right")`; the fitting then takes about five times longer.

```{code-cell} ipython3
AUDITORY_ROIS = {
    "A1": 24,
    "LBelt": 174,
    "MBelt": 173,
    "PBelt": 124,
}
HEMISPHERES = ("left",)

num_left_vertices = surface.atlas["left"].size
vertex_hemisphere = np.where(np.arange(atlas_labels.size) < num_left_vertices, "left", "right")

is_auditory = np.isin(atlas_labels, list(AUDITORY_ROIS.values()))
is_selected_hemisphere = np.isin(vertex_hemisphere, HEMISPHERES)
# Leave out vertices without a signal (e.g., on the medial wall)
has_signal = np.all([response.std(axis=1) > 0 for response in responses], axis=0)

fit_vertices = np.flatnonzero(is_auditory & is_selected_hemisphere & has_signal)
fit_vertices.size
```

## Defining the pRF model

We use a {py:class}`~prfmodel.models.prf.Gaussian1DCSSPRFModel`. For each vertex, it

1. evaluates a Gaussian over log frequency with center `mu` and width `sigma`,
2. weights the power at each frequency by the Gaussian and sums over frequencies,
3. compresses the summed response with the exponent `n` (Kay et al., 2013),
4. convolves the result with a hemodynamic response function (HRF),
5. scales and shifts it with `amplitude` and `baseline`.

With `n < 1`, a broadband sound drives a vertex less than the sum of its frequency components would predict.

In silent time frames, the weighted sum is zero. Because a power of zero has no useful gradient for `n < 1`, the CSS
model replaces responses below a small minimum (`1e-10`) by that minimum before the compression (see
{py:class}`~prfmodel.models.compression.CompressiveEncoder`). For very small exponents, this minimum is no longer
negligible: with `n = 0.1`, it becomes `1e-10 ** 0.1 = 0.1`.

```{code-cell} ipython3
from prfmodel.models.prf import Gaussian1DCSSPRFModel

Gaussian1DCSSPRFModel().parameter_names
```

The two-gamma parameters of the HRF (`delay`, `dispersion`, `undershoot`, `u_dispersion`, and `ratio`) default to the
Glover HRF. Like Hedger and Knapen (2021), we use the same HRF for all vertices: we set the weight of its time
derivative, `weight_deriv`, to zero and do not fit it.

+++

### Matching the predictions to the preprocessed responses

The responses were high-pass filtered with a Savitzky–Golay filter (a window of 201 TRs and a polynomial of order 3)
within each run. To compare predictions and responses, we filter the predictions in the same way.

The responses were filtered as whole runs, before the last 103 seconds were removed. Like the original analysis, we
filter the predictions of the shortened runs. The two filters only differ near the end of each run, where the filter
window no longer extends beyond the remaining time frames.

The fitters of prfmodel compute gradients of the predictions with Keras, so the filter must consist of Keras operations
(we cannot call {py:func}`scipy.signal.savgol_filter` on the predictions during fitting). The Savitzky–Golay filter is
linear, so we can write it as a matrix: filtering the identity matrix gives the matrix that smooths a timecourse, and
subtracting the smoothed timecourse from the original one removes the slow trends. Each run needs its own matrix,
because the trend of one run must not leak into the next.

```{code-cell} ipython3
from scipy.signal import savgol_filter

SG_WINDOW_LENGTH = 201
SG_POLYORDER = 3


def highpass_matrix(num_frames: int) -> np.ndarray:
    """Matrix that removes the Savitzky-Golay trend from a timecourse of one run."""
    identity = np.eye(num_frames)
    smoother = savgol_filter(identity, SG_WINDOW_LENGTH, SG_POLYORDER, axis=0, mode="interp")
    return identity - smoother
```

As in the [numerosity example](prf_1d_fmri_numerosity.md), we wrap the prediction function of a model (its `call`
method), so that the fitters compare the filtered predictions with the responses. The wrapped function cuts the
predictions of the concatenated runs into the separate runs, filters each run with its own matrix, and joins them
again. Because the matrices depend on the lengths of the runs, we create a new model for each set of runs.

```{code-cell} ipython3
from keras import ops

from prfmodel.models.base import BaseCanonical
from prfmodel.typing import Tensor


def with_highpass(model: BaseCanonical, run_lengths: list[int]) -> BaseCanonical:
    """Filter the predictions of a model with the high-pass filter of each of the given runs."""
    highpass_matrices = [highpass_matrix(num_frames) for num_frames in run_lengths]
    run_starts = np.cumsum([0, *run_lengths]).tolist()
    call = model.call

    def filtered_call(stimulus: PRFStimulus, parameters: pd.DataFrame, *args, **kwargs) -> Tensor:
        predictions = call(stimulus, parameters, *args, **kwargs)
        filtered_runs = [
            ops.matmul(predictions[:, start:end], ops.transpose(ops.cast(highpass, predictions.dtype)))
            for highpass, start, end in zip(highpass_matrices, run_starts[:-1], run_starts[1:], strict=True)
        ]
        return ops.concatenate(filtered_runs, axis=1)

    model.call = filtered_call
    return model
```

```{note}
The model convolves the concatenated runs with the HRF as one timecourse, so the response at the end of one run
spills over into the first seconds of the next run.
```

+++

## Fitting the pRF model to one fold

We first go through the fit for a single fold: we fit to runs 2, 3, and 4 and leave out run 1. Below, we repeat the
same steps for all four folds.

```{code-cell} ipython3
test_run = 0
train_runs = [run for run in range(NUM_RUNS) if run != test_run]

train_stimulus = make_stimulus(train_runs)
train_lengths = [run_lengths[run] for run in train_runs]
train_response = np.concatenate([responses[run] for run in train_runs], axis=1)[fit_vertices]

train_response.shape  # (num_vertices, num_frames)
```

Like Hedger and Knapen (2021), we fit the model in two steps (see also the
{doc}`CSS tutorial </tutorials/tutorials/css_prf_simulated>`):

- In **Step 1**, we fit a Gaussian pRF without compression. A grid search finds starting values for `mu` and `sigma`,
  least squares estimates `baseline` and `amplitude`, and stochastic gradient descent (SGD) refines all of them.
- In **Step 2**, we start the CSS model from the Gaussian estimates and fit all parameters, including `n`, with SGD.

+++

### Step 1: Gaussian pRF

We use the grid of Hedger and Knapen (2021): 50 preferred frequencies between 88 Hz and 8 kHz and 20 widths between
0.02 and 4 (in natural log units), both evenly spaced.

```{code-cell} ipython3
from prfmodel.fitters import GridFitter
from prfmodel.models.prf import Gaussian1DPRFModel

param_ranges = {
    "mu": np.linspace(np.log(MIN_PREFERRED_FREQUENCY), np.log(MAX_PREFERRED_FREQUENCY), 50),
    "sigma": np.linspace(0.02, 4.0, 20),
    # delay, dispersion, undershoot, u_dispersion, and ratio use the default Glover HRF parameters
    "weight_deriv": [0.0],
    "baseline": [0.0],
    "amplitude": [1.0],
}

gaussian_model = with_highpass(Gaussian1DPRFModel(), train_lengths)

grid_fitter = GridFitter(
    model=gaussian_model,
    stimulus=train_stimulus,
    compile_step=True,  # Setting 'compile_step=True' speeds up the fitting
)

grid_history, grid_params = grid_fitter.fit(
    data=train_response,
    parameter_values=param_ranges,
    batch_size=50,
)
grid_params
```

The grid search uses the correlation between predictions and responses, which ignores `baseline` and `amplitude`. We
estimate these two parameters with least squares.

```{code-cell} ipython3
from prfmodel.fitters import LeastSquaresFitter

ls_fitter = LeastSquaresFitter(model=gaussian_model, stimulus=train_stimulus)

ls_history, ls_params = ls_fitter.fit(
    data=train_response,
    parameters=grid_params,
    slope_name="amplitude",
    intercept_name="baseline",
)
ls_params
```

We refine the Gaussian parameters with SGD. An adapter optimizes `sigma` on a log scale, which keeps it positive. We
keep `weight_deriv` fixed, so that all vertices share the same HRF.

TODO: Constrain `mu` to 88 Hz to 8 kHz and `sigma` to 0.02 to 4, as Hedger and Knapen (2021) did, with the two-sided
`ParameterConstraint`.

```{code-cell} ipython3
from prfmodel.fitters import SGDFitter
from prfmodel.fitters.adapter import Adapter, ParameterTransform

gaussian_adapter = Adapter([ParameterTransform(["sigma"], transform_fun=ops.log, inverse_fun=ops.exp)])

_, gaussian_params = SGDFitter(
    model=gaussian_model,
    stimulus=train_stimulus,
    adapter=gaussian_adapter,
    compile_step=True,  # Setting 'compile_step=True' speeds up the fitting
).fit(
    data=train_response,
    init_parameters=ls_params,
    fixed_parameters=["weight_deriv"],
)
gaussian_params
```

### Step 2: CSS pRF

We add the compression exponent `n` with {py:func}`~prfmodel.models.prf.init_css_from_gaussian`. Like Hedger and
Knapen (2021), we start it at one, where the CSS model predicts the same response as the Gaussian model. We then fit
the CSS model with SGD, with `sigma` and `n` on a log scale.

TODO: Constrain `mu` to 88 Hz to 8 kHz, `sigma` to 0.02 to 4, and `n` to 0.01 to 2, as Hedger and Knapen (2021) did,
with the two-sided `ParameterConstraint`.

```{code-cell} ipython3
from prfmodel.models.prf import init_css_from_gaussian

css_adapter = Adapter([ParameterTransform(["sigma", "n"], transform_fun=ops.log, inverse_fun=ops.exp)])

css_model = with_highpass(Gaussian1DCSSPRFModel(), train_lengths)

sgd_fitter = SGDFitter(
    model=css_model,
    stimulus=train_stimulus,
    adapter=css_adapter,
    compile_step=True,  # Setting 'compile_step=True' speeds up the fitting
)

sgd_history, css_params = sgd_fitter.fit(
    data=train_response,
    init_parameters=init_css_from_gaussian(gaussian_params, n=1.0),
    fixed_parameters=["weight_deriv"],
)
css_params
```

### Evaluating the fit on the left-out run

We predict the response to the left-out run with the estimated parameters and compare it with the recorded response
using the coefficient of determination ($R^2$). Because the left-out run was not used for fitting, this cross-validated
$R^2$ shows how well the model generalizes to new sounds.

```{code-cell} ipython3
def r_squared(observed: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Coefficient of determination for each row of `observed` and `predicted`."""
    residual = ((observed - predicted) ** 2).sum(axis=1)
    total = ((observed - observed.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    return 1 - residual / total


test_stimulus = make_stimulus([test_run])
test_response = responses[test_run][fit_vertices]
test_model = with_highpass(Gaussian1DCSSPRFModel(), [run_lengths[test_run]])

test_prediction = np.asarray(test_model(test_stimulus, css_params))
xval_r2 = r_squared(test_response, test_prediction)

pd.Series(xval_r2).describe()
```

We plot the prediction for the vertex with the highest cross-validated $R^2$.

```{code-cell} ipython3
from prfmodel.plotting import plot_observed_predicted

best = np.argmax(xval_r2)

plot_observed_predicted(
    test_response[best],
    {"CSS": test_prediction[best]},
    xlabel="Time frame (in TR)",
    ylabel="BOLD response (in PSC)",
    figsize=(10, 3.5),
);
```

### Comparing with a null model

A vertex in auditory cortex may respond whenever there is sound, regardless of its frequency. Like Hedger and Knapen
(2021), we therefore also fit a null model that only codes whether there is sound. As in the original analysis, a
time frame counts as sound when the lowest frequency of the spectrogram (0 Hz) has non-zero power. In these
spectrograms, this is the case exactly when a time frame has power at any frequency, so the null model codes the film
clips as one and the rest periods between them as zero.

We build this null model with prfmodel as well: a stimulus with a single coordinate that is one when there is sound
and zero otherwise. With a single coordinate, the Gaussian only scales the stimulus, so the model reduces to a sound
regressor convolved with the HRF and high-pass filtered. Like Hedger and Knapen (2021), we estimate its `baseline` and
`amplitude` with least squares on the left-out run.

```{code-cell} ipython3
def null_model_r2(run: int, vertices: np.ndarray) -> np.ndarray:
    """R-squared of a model that only codes whether there is sound, fitted to one run."""
    has_sound = (spectrograms[run][:, 0] != 0).astype(float)
    null_stimulus = PRFStimulus(design=has_sound[:, np.newaxis], grid=np.zeros((1, 1)), frame_duration=TR)
    null_model = with_highpass(Gaussian1DPRFModel(), [run_lengths[run]])

    null_params = pd.DataFrame(
        {"mu": 0.0, "sigma": 1.0, "weight_deriv": 0.0, "baseline": 0.0, "amplitude": 1.0},
        index=range(vertices.size),
    )
    _, null_params = LeastSquaresFitter(model=null_model, stimulus=null_stimulus).fit(
        data=responses[run][vertices],
        parameters=null_params,
        slope_name="amplitude",
        intercept_name="baseline",
    )
    return r_squared(responses[run][vertices], np.asarray(null_model(null_stimulus, null_params)))


null_r2 = null_model_r2(test_run, fit_vertices)

pd.DataFrame({"null_r2": null_r2, "xval_r2": xval_r2}).describe()
```

TODO: Interpret the comparison once the data is available. Note that the null model is fitted to the left-out run
itself, which favors it.

+++

## Fitting all folds

We repeat the steps above for the other three folds and store the parameters and the cross-validated $R^2$ of each
vertex. For the first fold, we reuse the results from above.

```{code-cell} ipython3
def fit_fold(test_run: int) -> pd.DataFrame:
    """Fit the CSS pRF model to all runs except `test_run` and evaluate it on `test_run`."""
    train_runs = [run for run in range(NUM_RUNS) if run != test_run]
    train_stimulus = make_stimulus(train_runs)
    train_lengths = [run_lengths[run] for run in train_runs]
    train_response = np.concatenate([responses[run] for run in train_runs], axis=1)[fit_vertices]

    # Step 1: Gaussian pRF
    gaussian_model = with_highpass(Gaussian1DPRFModel(), train_lengths)
    _, grid_params = GridFitter(model=gaussian_model, stimulus=train_stimulus, compile_step=True).fit(
        data=train_response, parameter_values=param_ranges, batch_size=50
    )
    _, ls_params = LeastSquaresFitter(model=gaussian_model, stimulus=train_stimulus).fit(
        data=train_response, parameters=grid_params, slope_name="amplitude", intercept_name="baseline"
    )
    _, gaussian_params = SGDFitter(
        model=gaussian_model, stimulus=train_stimulus, adapter=gaussian_adapter, compile_step=True
    ).fit(data=train_response, init_parameters=ls_params, fixed_parameters=["weight_deriv"])

    # Step 2: CSS pRF
    css_model = with_highpass(Gaussian1DCSSPRFModel(), train_lengths)
    _, css_params = SGDFitter(
        model=css_model, stimulus=train_stimulus, adapter=css_adapter, compile_step=True
    ).fit(
        data=train_response,
        init_parameters=init_css_from_gaussian(gaussian_params, n=1.0),
        fixed_parameters=["weight_deriv"],
    )

    # Evaluation on the left-out run
    test_model = with_highpass(Gaussian1DCSSPRFModel(), [run_lengths[test_run]])
    test_prediction = np.asarray(test_model(make_stimulus([test_run]), css_params))

    css_params["xval_r2"] = r_squared(responses[test_run][fit_vertices], test_prediction)
    css_params["null_r2"] = null_model_r2(test_run, fit_vertices)
    css_params.index = pd.Index(fit_vertices, name="vertex")
    return css_params


# The first fold (test_run = 0) was already fitted above
first_fold = css_params.assign(xval_r2=xval_r2, null_r2=null_r2)
first_fold.index = pd.Index(fit_vertices, name="vertex")

fold_results = {test_run: first_fold} | {run: fit_fold(run) for run in range(NUM_RUNS) if run != test_run}
fold_params = pd.concat(fold_results, names=["fold", "vertex"]).sort_index()
fold_params
```

## Combining the folds

We combine the four folds into one estimate per vertex. Like Hedger and Knapen (2021), we average `mu`, `sigma`, and
`n` weighted by the cross-validated $R^2$ of each fold, so that folds in which the model generalized well count more.
Negative $R^2$ values are set to a small positive weight. The $R^2$ values themselves are averaged without weights.

```{code-cell} ipython3
weights = fold_params["xval_r2"].clip(lower=1e-5)


def weighted_mean(column: str) -> pd.Series:
    """Mean of a parameter over the folds of each vertex, weighted by the cross-validated R-squared."""
    weighted = (fold_params[column] * weights).groupby("vertex").sum()
    return weighted / weights.groupby("vertex").sum()


params = pd.DataFrame({column: weighted_mean(column) for column in ["mu", "sigma", "n"]})
params["xval_r2"] = fold_params["xval_r2"].groupby("vertex").mean()
params["null_r2"] = fold_params["null_r2"].groupby("vertex").mean()
params
```

### Converting the parameters

The parameters are on the log-frequency scale. We convert the preferred frequency `mu` to Hz.

To describe the tuning width, we use the full width at half maximum (FWHM) of the response to single tones. For a
single tone, the CSS model raises the Gaussian to the power `n`, which is again a Gaussian, with the width
$\sigma / \sqrt{n}$. Its half maximum lies $h = \sqrt{2 \ln 2} \, \sigma / \sqrt{n}$ away from `mu` on the log-frequency
axis, so the FWHM is $2h / \ln 2$ in octaves and $e^{\mu} (e^{h} - e^{-h})$ in Hz.

```{code-cell} ipython3
half_width = np.sqrt(2 * np.log(2)) * params["sigma"] / np.sqrt(params["n"])

params["preferred_frequency"] = np.exp(params["mu"])  # In Hz
params["fwhm_octaves"] = 2 * half_width / np.log(2)
params["fwhm_hz"] = np.exp(params["mu"]) * (np.exp(half_width) - np.exp(-half_width))

params[["preferred_frequency", "fwhm_octaves", "fwhm_hz", "n", "xval_r2"]].describe()
```

```{note}
Hedger and Knapen (2021) computed the FWHM numerically on the frequencies of the spectrogram. Their FWHM is cut off at
the lowest and highest frequency, whereas the formula above is not.
```

+++

## Projecting the parameters onto the cortical surface

We fill the parameters of the fitted vertices into arrays with one value per vertex of the surface. Vertices that were
not fitted, or whose cross-validated $R^2$ is low, are `NaN` and not shown.

TODO: Choose the $R^2$ threshold once the data is available.

```{code-cell} ipython3
R2_THRESHOLD = 0.05


def to_surface(values: pd.Series, threshold: float | None = R2_THRESHOLD) -> np.ndarray:
    """Place the values of the fitted vertices on the surface; other vertices are NaN."""
    surface_values = np.full(atlas_labels.size, np.nan)
    surface_values[values.index] = values.to_numpy()
    if threshold is not None:
        below_threshold = (params.loc[values.index, "xval_r2"] < threshold).to_numpy()
        surface_values[values.index[below_threshold]] = np.nan
    return surface_values
```

Auditory cortex covers only a small part of the surface. To see the maps in detail, we zoom in on it: we cut out the
part of the flat surface around the fitted vertices and plot only that part with
{py:func}`prfmodel.plotting.plot_surface_stat_map`. We keep the triangles of the surface mesh whose corners all lie in a
box around the fitted vertices, and number their vertices anew.

```{code-cell} ipython3
from nilearn.surface import InMemoryMesh, PolyMesh

from prfmodel.plotting import plot_surface_stat_map

ZOOM_MARGIN = 0.3  # Margin around the fitted vertices, relative to their extent on the flat surface


def crop_mesh(hemisphere: str) -> tuple[PolyMesh, np.ndarray]:
    """Cut out the part of the flat surface of a hemisphere around the fitted vertices.

    Returns the cropped mesh and, for each of its vertices, the index of that vertex on the whole surface.
    """
    part = surface.mesh.parts[hemisphere]
    coordinates = np.asarray(part.coordinates)
    faces = np.asarray(part.faces)

    # Index of the first vertex of this hemisphere on the whole surface (the left hemisphere comes first)
    offset = 0 if hemisphere == "left" else num_left_vertices
    roi_vertices = fit_vertices[vertex_hemisphere[fit_vertices] == hemisphere] - offset

    # Box around the fitted vertices on the flat surface (the first two coordinates)
    lower = coordinates[roi_vertices, :2].min(axis=0)
    upper = coordinates[roi_vertices, :2].max(axis=0)
    margin = ZOOM_MARGIN * (upper - lower)
    in_box = np.all((coordinates[:, :2] >= lower - margin) & (coordinates[:, :2] <= upper + margin), axis=1)

    # Keep the triangles with all corners in the box, and number their vertices from zero
    kept_faces = faces[in_box[faces].all(axis=1)]
    kept_vertices = np.unique(kept_faces)
    new_index = np.full(coordinates.shape[0], -1)
    new_index[kept_vertices] = np.arange(kept_vertices.size)

    mesh = PolyMesh(**{hemisphere: InMemoryMesh(coordinates[kept_vertices], new_index[kept_faces])})
    return mesh, offset + kept_vertices


cropped_meshes = {hemisphere: crop_mesh(hemisphere) for hemisphere in HEMISPHERES}


def plot_auditory_cortex(surface_values: np.ndarray, title: str, **kwargs) -> None:
    """Plot values of the whole surface on the cropped surface around auditory cortex of each hemisphere."""
    for hemisphere, (mesh, vertices) in cropped_meshes.items():
        plot_surface_stat_map(
            mesh, surface_values[vertices], hemisphere=hemisphere, title=f"{title} ({hemisphere})", **kwargs
        )
```

We show the cross-validated $R^2$, the preferred frequency, the tuning width, and the compression exponent in auditory
cortex. The color ranges follow Hedger and Knapen (2021).

```{code-cell} ipython3
plot_auditory_cortex(to_surface(params["xval_r2"], threshold=None), "Cross-validated R²", vmin=0.0, vmax=0.4)
```

```{code-cell} ipython3
plot_auditory_cortex(
    to_surface(params["preferred_frequency"]),
    "Preferred frequency (Hz)",
    vmin=100.0,
    vmax=3000.0,
    cmap="nipy_spectral",
)
```

```{code-cell} ipython3
plot_auditory_cortex(to_surface(params["fwhm_hz"]), "Tuning width (FWHM, Hz)", vmin=0.0, vmax=8500.0, cmap="viridis")
```

```{code-cell} ipython3
plot_auditory_cortex(to_surface(params["n"]), "Compression exponent n", vmin=0.1, vmax=0.4)
```

TODO: Describe the maps.

+++

## Differences from the original analysis

TODO: Shorten or remove this section once the results are compared with Hedger and Knapen (2021).

- **Frequency axis:** The original analysis kept the 0 Hz bin and set its log frequency to zero. We leave out this bin.
- **Gaussian normalization:** prfmodel's Gaussian integrates to one (see {doc}`Important details </important_details>`),
  whereas the original Gaussian has a peak of one. This only changes the scale of `amplitude`.
- **HRF:** The original analysis used the SPM HRF with its time derivative. We use the default HRF of prfmodel, the
  Glover HRF, without the derivative.
- **Optimizer:** The original analysis refined the grid search estimates with bounded iterative optimization. We use
  SGD with {py:class}`~prfmodel.fitters.SGDFitter`.
- **Vertices:** We only fit the vertices of A1 and the belt areas in the left hemisphere.
- **FWHM:** We compute the FWHM analytically (see above).

+++

## Conclusion

In this example, we fitted a one-dimensional CSS pRF model to the responses of auditory cortex while participants
watched movies. The spectrogram of the soundtrack served as the stimulus on a log-frequency axis. We filtered the predictions in
the same way as the responses, fitted the model with leave-one-run-out cross-validation, and combined the folds into
maps of preferred frequency, tuning width, and compression on the cortical surface.

+++

## References

+++

Glasser, M. F., Coalson, T. S., Robinson, E. C., Hacker, C. D., Harwell, J., Yacoub, E., ... Van Essen, D. C. (2016).
A multi-modal parcellation of human cerebral cortex. *Nature, 536*(7615), 171–178. https://doi.org/10.1038/nature18933

Hedger, N., & Knapen, T. (2021). Naturalistic audiovisual stimulation reveals the topographic organization of human
auditory cortex. *bioRxiv*. https://doi.org/10.1101/2021.07.05.447566

Kay, K. N., Winawer, J., Mezer, A., & Wandell, B. A. (2013). Compressive spatial summation in human visual cortex.
*Journal of Neurophysiology, 110*(2), 481–494. https://doi.org/10.1152/jn.00105.2013
