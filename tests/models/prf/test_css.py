"""Tests for compressive spatial summation pRF model class."""

import numpy as np
import pandas as pd
import pytest
from keras import ops
from pytest_regressions.num_regression import NumericRegressionFixture
from prfmodel.models.prf import Gaussian1DCSSPRFModel
from prfmodel.models.prf import Gaussian1DPRFModel
from prfmodel.models.prf import Gaussian2DCSSPRFModel
from prfmodel.models.prf import Gaussian2DPRFModel
from prfmodel.models.prf import init_css_from_gaussian
from prfmodel.stimuli import PRFStimulus
from tests.conftest import PRFStimulusSetup
from tests.models.conftest import parametrize_dtype


class TestCompressiveGaussian2DPRFModel(PRFStimulusSetup):
    """Tests for compressive spatial summation 2D Gaussian PRF model."""

    @pytest.fixture
    def css_model(self):
        """PRF model object."""
        return Gaussian2DCSSPRFModel()

    @pytest.fixture
    def params(self):
        """Dataframe with parameters."""
        return pd.DataFrame(
            {
                "mu_x": [0.0, 1.0, 0.0],
                "mu_y": [1.0, 0.0, 0.0],
                "sigma": [1.0, 2.0, 3.0],
                "delay": [6.0, 7.0, 5.0],
                "dispersion": [0.9, 1.0, 0.8],
                "undershoot": [12.0, 11.0, 13.0],
                "u_dispersion": [0.9, 1.0, 0.8],
                "ratio": [0.48, 0.48, 0.48],
                "weight_deriv": [0.5, 0.5, 0.5],
                "baseline": [0.0, 0.1, 0.2],
                "amplitude": [0.11, 0.2, 0.27],
                "n": [0.9, 1.1, 0.1],
            },
        )

    def test_predict(
        self,
        css_model: Gaussian2DPRFModel,
        stimulus: PRFStimulus,
        params: pd.DataFrame,
    ):
        """Test that model prediction returns correct shape."""
        resp = css_model(stimulus, params)

        assert resp.shape == (params.shape[0], stimulus.design.shape[0])

    def test_predict_regression_css(
        self,
        num_regression: NumericRegressionFixture,
        css_model: Gaussian2DPRFModel,
        stimulus: PRFStimulus,
        params: pd.DataFrame,
    ):
        """Test that model prediction matches reference file."""
        resp = css_model(stimulus, params)

        num_regression.check(
            {f"response_{i}": x for i, x in enumerate(resp)},
            default_tolerance={"atol": 1e-4},
        )


class TestCompressiveGaussian1DPRFModel:
    """Tests for compressive spatial summation 1D Gaussian PRF model."""

    num_frames: int = 30
    num_coordinates: int = 12

    @pytest.fixture
    def stimulus(self):
        """1D pRF stimulus with a strictly positive design, like a spectrogram.

        A strictly positive design keeps the encoded response above the `min_response` floor of the compressive
        encoder, so the identities below hold without an absolute tolerance for the floor.

        """
        rng = np.random.default_rng(0)
        grid = np.expand_dims(np.linspace(-3.0, 3.0, self.num_coordinates), 1)
        design = rng.uniform(0.1, 1.0, (self.num_frames, self.num_coordinates))

        return PRFStimulus(design=design, grid=grid, frame_duration=1.0)

    @pytest.fixture
    def gaussian_params(self):
        """Dataframe with Gaussian parameters."""
        return pd.DataFrame(
            {
                "mu": [-1.0, 0.0, 2.0],
                "sigma": [0.5, 1.0, 2.0],
                "delay": [6.0, 7.0, 5.0],
                "dispersion": [0.9, 1.0, 0.8],
                "undershoot": [12.0, 11.0, 13.0],
                "u_dispersion": [0.9, 1.0, 0.8],
                "ratio": [0.48, 0.48, 0.48],
                "weight_deriv": [0.5, 0.5, 0.5],
                "baseline": [0.0, 0.1, 0.2],
                "amplitude": [0.11, 0.2, 0.27],
            },
        )

    @pytest.fixture
    def params(self, gaussian_params: pd.DataFrame):
        """Dataframe with CSS parameters."""
        return gaussian_params.assign(n=[0.9, 1.1, 0.1])

    def test_parameter_names(self):
        """Test that the model has the 1D Gaussian parameters plus the compression exponent."""
        css_names = Gaussian1DCSSPRFModel().parameter_names
        gaussian_names = Gaussian1DPRFModel().parameter_names

        assert set(css_names) == {*gaussian_names, "n"}
        assert len(css_names) == len(set(css_names))

    @parametrize_dtype
    def test_predict(self, stimulus: PRFStimulus, params: pd.DataFrame, dtype: str):
        """Test that model prediction returns correct shape."""
        resp = Gaussian1DCSSPRFModel()(stimulus, params, dtype=dtype)

        assert resp.shape == (params.shape[0], stimulus.design.shape[0])

    def test_predict_regression_css_1d(
        self,
        num_regression: NumericRegressionFixture,
        stimulus: PRFStimulus,
        params: pd.DataFrame,
    ):
        """Test that model prediction matches reference file."""
        resp = Gaussian1DCSSPRFModel()(stimulus, params)

        num_regression.check(
            {f"response_{i}": x for i, x in enumerate(resp)},
            default_tolerance={"atol": 1e-4},
        )

    def test_predict_is_compressed_gaussian(self, stimulus: PRFStimulus, params: pd.DataFrame):
        """Test that, without impulse and scaling, the prediction is the encoded Gaussian response to the power `n`."""
        css_model = Gaussian1DCSSPRFModel(impulse_model=None, scaling_model=None)
        gaussian_model = Gaussian1DPRFModel(impulse_model=None, scaling_model=None)

        observed = ops.convert_to_numpy(css_model(stimulus, params, dtype="float64"))
        encoded = ops.convert_to_numpy(gaussian_model(stimulus, params, dtype="float64"))
        expected = encoded ** params[["n"]].to_numpy()

        np.testing.assert_allclose(observed, expected, rtol=1e-10)

    def test_unit_exponent_is_gaussian(self, stimulus: PRFStimulus, gaussian_params: pd.DataFrame):
        """Test that the full model with `n=1` predicts the same response as the 1D Gaussian model."""
        css_params = init_css_from_gaussian(gaussian_params, n=1.0)

        observed = ops.convert_to_numpy(Gaussian1DCSSPRFModel()(stimulus, css_params, dtype="float64"))
        expected = ops.convert_to_numpy(Gaussian1DPRFModel()(stimulus, gaussian_params, dtype="float64"))

        np.testing.assert_allclose(observed, expected, rtol=1e-10)
