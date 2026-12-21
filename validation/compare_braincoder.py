"""Validate prfmodel's 2D Gaussian and 1D von Mises pRFs against braincoder.

Comparison strategy (2D Gaussian)
---------------------------------
We compare the pre-HRF neural response: the dot product of the Gaussian RF
with the stimulus design matrix.

HRF comparison is not possible with braincoder: GaussianPRF2D has no HRF
convolution option, so the only meaningful cross-package check is the spatial
encoding step.

- prfmodel: Gaussian2DPRFModel(impulse_model=None, scaling_model=None)
- braincoder: GaussianPRF2D.predict() - this class has no HRF convolution option,
  so it matches prfmodel's no-HRF setup.

Coordinate conventions
----------------------
prfmodel stimulus grid: shape (H, W, 2), last axis = [y, x] in visual-angle degrees.
braincoder GaussianPRF2D:
  - paradigm: (n_timepoints, H, W) - same layout as prfmodel's design
  - grid_coordinates: DataFrame with columns ['x', 'y'] in visual-angle degrees,
    one row per spatial pixel (H*W rows total, row-major / C order)
  - parameters: DataFrame with columns ['x', 'y', 'sd', 'amplitude', 'baseline']
    where 'x'/'y' are the RF centre and 'sd' is sigma

Comparison strategy (1D von Mises)
----------------------------------
braincoder's VonMisesPRF evaluates the tuning curve at one angle per paradigm row:
amplitude * von_mises_pdf(angle, mu, kappa) + baseline. It has no stimulus grid and no HRF.
prfmodel's VonMises1DPRFModel integrates the tuning profile over a grid of angles with the
design. With a one-hot design (each frame shows exactly one grid angle), both reduce to the
same point evaluation, so the frames are compared one-to-one.

- prfmodel: VonMises1DPRFModel(impulse_model=None, scaling_model=None)
- braincoder: VonMisesPRF.predict() with amplitude=1 and baseline=0

Both packages normalize the density by 2 * pi * I0(kappa), so besides the shared normalized
comparison the absolute values are compared too. That catches a normalization (scale) bug,
which the normalized comparison cannot.

The presentation order is shuffled and the parameters include units tuned close to +/-pi,
so that wraparound at the edge of the angle range is exercised.

Installation
------------
pip install git+https://github.com/Gilles86/braincoder.git
(requires tensorflow and tensorflow-probability)
"""

import sys
from collections.abc import Callable
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import tensorflow as tf
    from braincoder.models import GaussianPRF2D
    from braincoder.models import VonMisesPRF
except ImportError:
    print(
        "ERROR: braincoder is not installed.\n"
        "Install with: pip install git+https://github.com/Gilles86/braincoder.git\n"
        "Note: braincoder requires tensorflow and tensorflow-probability.",
    )
    sys.exit(1)

# Force float32 globally so all TF operations use a consistent dtype.
tf.keras.backend.set_floatx("float32")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import BASE_MODEL_PARAMS
from shared import RTOL
from shared import PRFStimulus
from shared import compare_predictions
from shared import load_stimulus
from shared import make_params
from shared import prfmodel_response
from prfmodel.models.prf import VonMises1DPRFModel

# Number of evenly spaced angles in the von Mises stimulus grid and how often each is presented
VON_MISES_NUM_ANGLES: int = 24
VON_MISES_NUM_REPEATS: int = 3

# Von Mises units: preferred angle (radians) and concentration. Units near +/-pi exercise the wraparound.
# kappa stays moderate because braincoder evaluates the unscaled exp(kappa * cos) in float32.
VON_MISES_PARAMS: pd.DataFrame = pd.DataFrame(
    {
        "mu": [0.0, 1.3, -2.2, 3.0, -3.1],
        "kappa": [0.5, 2.0, 5.0, 10.0, 25.0],
    },
)


def _braincoder_response(stimulus: PRFStimulus) -> np.ndarray:
    """Compute pre-HRF response using braincoder's GaussianPRF2D.

    Returns a 1-D array of length n_frames.
    """
    # prfmodel grid: (H, W, 2) with [:,:,0]=y, [:,:,1]=x.
    # braincoder expects rows=pixels, columns=['x', 'y'].
    grid_flat = stimulus.grid.reshape(-1, 2)  # (H*W, 2)
    grid_coordinates = pd.DataFrame(
        {"x": grid_flat[:, 1], "y": grid_flat[:, 0]},  # swap [y, x] -> [x, y]
    ).astype("float32")

    bc_params = pd.DataFrame(
        {
            "x": [BASE_MODEL_PARAMS["mu_x"]],
            "y": [BASE_MODEL_PARAMS["mu_y"]],
            "sd": [BASE_MODEL_PARAMS["sigma"]],
            "amplitude": [BASE_MODEL_PARAMS["amplitude"]],
            "baseline": [0.0],  # no baseline: matches prfmodel with scaling_model=None
        },
    ).astype("float32")

    model = GaussianPRF2D(
        paradigm=stimulus.design.astype("float32"),
        grid_coordinates=grid_coordinates,
    )
    prediction = model.predict(parameters=bc_params)  # DataFrame (T, 1)

    return np.asarray(prediction).ravel()


def check_pre_hrf(stimulus: PRFStimulus) -> None:
    """Assert that prfmodel and braincoder agree on the spatial encoding step."""
    params = make_params()
    ref = prfmodel_response(stimulus, params, with_hrf=False)
    bc = _braincoder_response(stimulus)
    if not compare_predictions(ref, bc, "braincoder (pre-HRF)"):
        msg = (
            f"prfmodel and braincoder disagree on the pre-HRF response by more than {RTOL:.0e} of "
            "peak. This is the spatial encoding step. braincoder's GaussianPRF2D has no HRF "
            "convolution, so this is the only cross-check available against it; a failure means "
            "the receptive field, the stimulus grid convention, or the projection disagrees."
        )
        raise AssertionError(msg)


def _von_mises_stimulus() -> tuple[PRFStimulus, np.ndarray]:
    """Return a one-hot circular stimulus and the angle shown in each frame.

    The grid holds evenly spaced angles in [-pi, pi). Each angle is shown `VON_MISES_NUM_REPEATS` times
    in a shuffled order, one angle per frame.
    """
    grid_angles = np.linspace(-np.pi, np.pi, VON_MISES_NUM_ANGLES, endpoint=False)

    rng = np.random.default_rng(0)
    order = rng.permutation(np.tile(np.arange(VON_MISES_NUM_ANGLES), VON_MISES_NUM_REPEATS))

    stimulus = PRFStimulus(
        design=np.eye(VON_MISES_NUM_ANGLES)[order],
        grid=np.expand_dims(grid_angles, 1),
        frame_duration=1.0,
    )

    return stimulus, grid_angles[order]


def _prfmodel_von_mises_response(stimulus: PRFStimulus) -> np.ndarray:
    """Compute the pre-HRF von Mises response with prfmodel; shape (n_units, n_frames)."""
    model = VonMises1DPRFModel(impulse_model=None, scaling_model=None)
    return np.asarray(model(stimulus, VON_MISES_PARAMS))


def _braincoder_von_mises_response(frame_angles: np.ndarray) -> np.ndarray:
    """Compute the von Mises response with braincoder's VonMisesPRF; shape (n_units, n_frames)."""
    bc_params = VON_MISES_PARAMS.assign(amplitude=1.0, baseline=0.0)[
        ["mu", "kappa", "amplitude", "baseline"]  # braincoder reads the columns by position
    ].astype("float32")

    model = VonMisesPRF(paradigm=np.expand_dims(frame_angles, 1).astype("float32"))
    prediction = model.predict(parameters=bc_params)  # DataFrame (T, n_units)

    return np.asarray(prediction).T


def check_von_mises(rtol: float = RTOL) -> None:
    """Assert that prfmodel and braincoder agree on the 1D von Mises tuning, in shape and in scale."""
    stimulus, frame_angles = _von_mises_stimulus()
    ref = _prfmodel_von_mises_response(stimulus)
    bc = _braincoder_von_mises_response(frame_angles)

    if ref.shape != bc.shape:
        msg = f"prfmodel and braincoder von Mises predictions have different shapes: {ref.shape} vs {bc.shape}"
        raise AssertionError(msg)

    failed = []

    for i, unit in VON_MISES_PARAMS.iterrows():
        label = f"braincoder von Mises (mu={unit['mu']}, kappa={unit['kappa']})"
        shape_ok = compare_predictions(ref[i], bc[i], label, rtol=rtol)

        # Both packages normalize by 2 * pi * I0(kappa), so the unnormalized values must agree as well
        scale_error = float(np.abs(ref[i] - bc[i]).max() / np.abs(bc[i]).max())
        scale_ok = scale_error <= rtol
        status = "PASS" if scale_ok else "FAIL"
        print(f"{status}  prfmodel vs {label} (absolute)  peak_rel_error={scale_error:.2e}  tol={rtol}")

        if not (shape_ok and scale_ok):
            failed.append(label)

    if failed:
        msg = (
            f"prfmodel and braincoder disagree on the von Mises tuning by more than {rtol:.0e} of peak for: "
            f"{', '.join(failed)}. A normalized failure means the tuning shape or the angle convention "
            "(e.g., wraparound) disagrees; an absolute failure alone means the normalization by "
            "2 * pi * I0(kappa) disagrees."
        )
        raise AssertionError(msg)


def _passes(check: Callable[[], None]) -> bool:
    """Run a check, print its failure message if it fails, and return whether it passed."""
    try:
        check()
    except AssertionError as exc:
        print(f"\n{exc}\n")
        return False

    return True


def main() -> None:
    """Run braincoder comparisons and exit with 0 if all pass, 1 if any fails."""
    stimulus = load_stimulus()

    # Run every check, so that one failure does not hide the others
    results = [
        _passes(lambda: check_pre_hrf(stimulus)),
        _passes(check_von_mises),
    ]

    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
