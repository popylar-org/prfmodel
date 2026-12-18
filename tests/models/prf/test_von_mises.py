"""Test von Mises pRF model classes."""

import numpy as np
import pandas as pd
import pytest
from scipy import special
from prfmodel.exceptions import ShapeMismatchError
from prfmodel.models.prf import VonMises1DPRFTuning
from prfmodel.stimuli import PRFStimulus
from tests.models.conftest import parametrize_dtype


class TestVonMises1DPRFTuning:
    """Tests for VonMises1DPRFTuning class."""

    num_angles = 16

    @pytest.fixture
    def angles(self):
        """Angles evenly spaced on the circle, without duplicating -pi and pi."""
        return np.linspace(-np.pi, np.pi, self.num_angles, endpoint=False)

    @pytest.fixture
    def stimulus(self, angles: np.ndarray):
        """1D pRF stimulus with a circular grid of angles."""
        return PRFStimulus(
            design=np.eye(self.num_angles),
            grid=np.expand_dims(angles, 1),
            frame_duration=1.0,
        )

    @pytest.fixture
    def response_model(self):
        """Response model object."""
        return VonMises1DPRFTuning()

    @pytest.fixture
    def params(self):
        """Parameters for 3 units."""
        return pd.DataFrame(
            {
                "mu": [0.0, np.pi / 2, -3.0],
                "kappa": [1.0, 5.0, 20.0],
            },
        )

    def test_parameter_names(self, response_model: VonMises1DPRFTuning):
        """Test that correct parameter names are returned."""
        assert response_model.parameter_names == ["mu", "kappa"]

    @parametrize_dtype
    def test_predict(
        self,
        response_model: VonMises1DPRFTuning,
        stimulus: PRFStimulus,
        params: pd.DataFrame,
        dtype: str,
    ):
        """Test that response prediction returns correct shape."""
        preds = response_model(stimulus, params, dtype)

        # Check result shape (num_units, num_coordinates)
        assert preds.shape == (params.shape[0], stimulus.design.shape[1])

    @pytest.mark.float64
    def test_predict_values(
        self,
        response_model: VonMises1DPRFTuning,
        stimulus: PRFStimulus,
        params: pd.DataFrame,
        angles: np.ndarray,
    ):
        """Test that the predicted profile matches the von Mises density with the Bessel function from scipy."""
        preds = response_model(stimulus, params, "float64")

        mu = params[["mu"]].to_numpy()
        kappa = params[["kappa"]].to_numpy()
        expected = np.exp(kappa * np.cos(angles - mu)) / (2 * np.pi * special.i0(kappa))

        np.testing.assert_allclose(preds, expected, rtol=1e-7)

    @pytest.mark.float64
    def test_predict_wraps_around(self, response_model: VonMises1DPRFTuning, stimulus: PRFStimulus):
        """Test that a unit tuned close to pi responds like a unit tuned close to zero, shifted by pi.

        Shifting the preferred angle by pi must rotate the profile on the circle rather than push it off the edge of
        the grid, as it would for a Gaussian.

        """
        params = pd.DataFrame({"mu": [0.0, np.pi], "kappa": [5.0, 5.0]})

        preds = response_model(stimulus, params, "float64")

        # A shift by pi is half of the grid
        np.testing.assert_allclose(preds[1], np.roll(preds[0], self.num_angles // 2), rtol=1e-7)

    @pytest.mark.float64
    def test_predict_flat(self, response_model: VonMises1DPRFTuning, stimulus: PRFStimulus):
        """Test that a concentration of zero gives a flat profile at the uniform density on the circle."""
        params = pd.DataFrame({"mu": [0.0, 2.0], "kappa": [0.0, 0.0]})

        preds = response_model(stimulus, params, "float64")

        np.testing.assert_allclose(preds, 1 / (2 * np.pi))

    def test_predict_2d_stimulus_error(self, response_model: VonMises1DPRFTuning, params: pd.DataFrame):
        """Test that a stimulus with a 2D grid raises an error."""
        y, x = np.meshgrid(np.linspace(-1, 1, 3), np.linspace(-1, 1, 4), indexing="ij")
        stimulus = PRFStimulus(
            design=np.ones((2, 3, 4)),
            grid=np.stack((y, x), axis=-1),
            frame_duration=1.0,
        )

        with pytest.raises(ShapeMismatchError):
            response_model(stimulus, params)
