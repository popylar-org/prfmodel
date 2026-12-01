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
from prfmodel.models.prf import Gaussian2DPRFModel
from prfmodel.stimuli import PRFStimulus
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
