"""Tests that pin the numerical precision of float64 predictions.

A prediction can have dtype float64 without having float64 precision: if one stage of the pipeline computes in
float32 and a later stage casts back, the dtype is restored but the lost digits are not. Checking the dtype of a
prediction cannot detect this, so its values are compared against a float64 reference instead.

"""

import keras
import numpy as np
import pandas as pd
import pytest
from keras import ops
from prfmodel.models.base import BaseStimulusEncoder
from prfmodel.models.prf import Gaussian2DPRFModel
from prfmodel.stimuli import PRFStimulus
from prfmodel.stimuli import PRFStimulusTensors
from prfmodel.typing import Tensor
from prfmodel.utils import TensorFrame
from tests.conftest import PRFStimulusSetup
from tests.reference import _oracle

# Reference values are computed in float64
pytestmark = pytest.mark.float64

# Since version 3.12, the type promotion in Keras returns float32 for float64 inputs, except with the TensorFlow
# backend. With the PyTorch backend, this affects `ops.tensordot`, which encodes the stimulus. The condition checks the
# promotion instead of the Keras version, because later versions can be configured to keep float64.
# See https://github.com/keras-team/keras/issues/23704
xfail_torch_float64 = pytest.mark.xfail(
    keras.backend.backend() == "torch" and keras.backend.result_type("float64", "float64") != "float64",
    reason="Keras computes some operations on float64 tensors in float32 with the torch backend",
    raises=AssertionError,
    strict=True,
)


class _NumpyStimulusEncoder(BaseStimulusEncoder[PRFStimulus, PRFStimulusTensors]):
    """Stimulus encoder that uses NumPy, so that the type promotion in Keras cannot reduce its precision."""

    @property
    def parameter_names(self) -> list:
        return []

    def call(self, stimulus: PRFStimulusTensors, response: Tensor, parameters: TensorFrame) -> Tensor:
        encoded = np.einsum("uhw,thw->ut", ops.convert_to_numpy(response), ops.convert_to_numpy(stimulus.design))

        return ops.convert_to_tensor(encoded, dtype=parameters.dtype)


class TestFloat64Precision(PRFStimulusSetup):
    """Tests that predictions with dtype float64 have float64 precision."""

    @pytest.fixture
    def params(self):
        """Dataframe with parameters."""
        return pd.DataFrame(
            {
                "mu_y": [1.0, -0.5],
                "mu_x": [-1.0, 0.5],
                "sigma": [1.0, 1.5],
                "delay": [6.0, 5.0],
                "dispersion": [1.0, 0.9],
                "undershoot": [16.0, 12.0],
                "u_dispersion": [1.0, 0.9],
                "ratio": [1 / 6, 0.48],
                "weight_deriv": [0.0, 0.5],
                "baseline": [0.1, -0.3],
                "amplitude": [1.2, -2.0],
            },
        )

    @xfail_torch_float64
    def test_prediction_matches_float64_reference(self, stimulus: PRFStimulus, params: pd.DataFrame):
        """Test that a float64 prediction agrees with the reference beyond float32 precision.

        The relative tolerance separates the two precisions. Predictions computed entirely in float64 agree with the
        reference to about 1e-12, whereas a single stage computed in float32 increases the error to about 1e-6.

        """
        observed = ops.convert_to_numpy(Gaussian2DPRFModel()(stimulus, params, dtype="float64"))

        expected = _oracle.predict(stimulus, params, frames=_oracle.impulse_frames())

        np.testing.assert_allclose(observed, expected, rtol=1e-9)

    def test_precision_loss_is_limited_to_float32_encoding(self, stimulus: PRFStimulus, params: pd.DataFrame):
        """Test that a float64 prediction loses no more precision than by encoding the stimulus in float32.

        This is the only known loss (see `xfail_torch_float64`). While it exists, the test above is expected to fail
        however large the error is, so it cannot detect a loss that has a different cause. This test can, because it
        is never expected to fail:

        - With an encoder that always keeps float64, the prediction must agree with the reference to the same tolerance
          as in the test above. The known loss cannot affect this, so a failure means that another stage (the tuning,
          the impulse response, the convolution, or the scaling) has lost precision.
        - With the default encoder, the prediction may only differ by the rounding error of float32. A larger difference
          means that the encoder has lost more precision than the known loss explains.

        The rounding error of the encoder scales with the response, not with the prediction, which is close to zero
        where the response and the baseline cancel. The second difference is therefore relative to the peak of each
        unit. It also depends on the order in which the backend sums over the stimulus grid, which differs between
        CPUs: it is about 2e-7 for vectorized sums and at most 2e-6 for sequential sums, whereas float16 precision in
        the encoder increases it to at least 8e-6.

        """
        expected = _oracle.predict(stimulus, params, frames=_oracle.impulse_frames())

        model = Gaussian2DPRFModel(encoding_model=_NumpyStimulusEncoder())
        observed_numpy_encoder = ops.convert_to_numpy(model(stimulus, params, dtype="float64"))

        np.testing.assert_allclose(
            observed_numpy_encoder,
            expected,
            rtol=1e-9,
            err_msg="A stage other than the stimulus encoding has lost float64 precision",
        )

        observed = ops.convert_to_numpy(Gaussian2DPRFModel()(stimulus, params, dtype="float64"))

        peak = np.max(np.abs(observed_numpy_encoder), axis=1, keepdims=True)

        np.testing.assert_allclose(
            observed / peak,
            observed_numpy_encoder / peak,
            rtol=0.0,
            atol=5e-6,
            err_msg="The stimulus encoding has lost more precision than by computing in float32",
        )
