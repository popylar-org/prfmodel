"""Test von Mises pRF model classes."""

import numpy as np
import pandas as pd
import pytest
from scipy import special
from prfmodel.exceptions import ShapeMismatchError
from prfmodel.impulse import DerivativeTwoGammaImpulse
from prfmodel.impulse.base import BaseImpulse
from prfmodel.models.base import BaseStimulusEncoder
from prfmodel.models.prf import PRFStimulusEncoder
from prfmodel.models.prf import VonMises1DPRFModel
from prfmodel.models.prf import VonMises1DPRFTuning
from prfmodel.models.prf.canonical import CanonicalPRFModel
from prfmodel.scaling import BaselineAmplitude
from prfmodel.scaling.base import BaseScaling
from prfmodel.stimuli import PRFStimulus
from tests.models.conftest import parametrize_dtype

# Relative tolerance for comparisons that should hold to float precision. It allows float32 precision, because the
# JAX test job computes in float32 even when the tests request float64. Real errors in the formula or the
# normalization are many orders of magnitude larger.
_RTOL = 1e-5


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
        preds = response_model(stimulus, params, dtype="float64")

        mu = params[["mu"]].to_numpy()
        kappa = params[["kappa"]].to_numpy()
        expected = np.exp(kappa * np.cos(angles - mu)) / (2 * np.pi * special.i0(kappa))

        np.testing.assert_allclose(preds, expected, rtol=_RTOL)

    @pytest.mark.float64
    def test_predict_wraps_around(self, response_model: VonMises1DPRFTuning, stimulus: PRFStimulus):
        """Test that a unit tuned close to pi responds like a unit tuned close to zero, shifted by pi.

        Shifting the preferred angle by pi must rotate the profile on the circle rather than push it off the edge of
        the grid, as it would for a Gaussian.

        """
        params = pd.DataFrame({"mu": [0.0, np.pi], "kappa": [5.0, 5.0]})

        preds = response_model(stimulus, params, dtype="float64")

        # A shift by pi is half of the grid
        np.testing.assert_allclose(preds[1], np.roll(preds[0], self.num_angles // 2), rtol=_RTOL)

    @pytest.mark.float64
    def test_predict_flat(self, response_model: VonMises1DPRFTuning, stimulus: PRFStimulus):
        """Test that a concentration of zero gives a flat profile at the uniform density on the circle."""
        params = pd.DataFrame({"mu": [0.0, 2.0], "kappa": [0.0, 0.0]})

        preds = response_model(stimulus, params, dtype="float64")

        np.testing.assert_allclose(preds, 1 / (2 * np.pi), rtol=_RTOL)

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


class TestVonMises1DPRFModel(TestVonMises1DPRFTuning):
    """Tests for the VonMises1DPRFModel class.

    Does not include regression tests because the class only combines the von Mises tuning, which is tested against
    scipy above, with the same submodels as Gaussian2DPRFModel, which has regression tests.

    """

    @pytest.fixture
    def prf_model(self):
        """PRF model object."""
        return VonMises1DPRFModel()

    @pytest.fixture
    def impulse_model(self):
        """Impulse model object."""
        return DerivativeTwoGammaImpulse()

    @pytest.fixture
    def temporal_model(self):
        """Temporal model object."""
        return BaselineAmplitude()

    @pytest.fixture
    def params(self):
        """Dataframe with parameters."""
        return pd.DataFrame(
            {
                "mu": [0.0, np.pi / 2, -3.0],
                "kappa": [1.0, 5.0, 20.0],
                "delay": [6.0, 7.0, 5.0],
                "dispersion": [0.9, 1.0, 0.8],
                "undershoot": [12.0, 11.0, 13.0],
                "u_dispersion": [0.9, 1.0, 0.8],
                "ratio": [0.48, 0.48, 0.48],
                "weight_deriv": [0.5, 0.5, 0.5],
                "baseline": [0.0, 0.1, 0.2],
                "amplitude": [1.1, 1.0, 0.9],
            },
        )

    def test_submodels_inherit_basemodel(self):
        """Test that submodels that do not inherit from BaseModel raise an error."""
        with pytest.raises(TypeError):
            VonMises1DPRFModel(impulse_model="test")

        with pytest.raises(TypeError):
            VonMises1DPRFModel(scaling_model="test")

    def test_parameter_names(  # type: ignore[override] # pytest injects fixtures by name
        self,
        prf_model: VonMises1DPRFModel,
        impulse_model: DerivativeTwoGammaImpulse,
        temporal_model: BaselineAmplitude,
        response_model: VonMises1DPRFTuning,
    ):
        """Test that parameter names of composite model match parameter names of submodels."""
        param_names = response_model.parameter_names
        param_names.extend(impulse_model.parameter_names)
        param_names.extend(temporal_model.parameter_names)

        assert prf_model.parameter_names == list(dict.fromkeys(param_names))

    @pytest.mark.parametrize(
        "temporal_model",
        [None, BaselineAmplitude, BaselineAmplitude()],
    )
    @pytest.mark.parametrize(
        "impulse_model",
        [None, DerivativeTwoGammaImpulse, DerivativeTwoGammaImpulse()],
    )
    @pytest.mark.parametrize("encoding_model", [PRFStimulusEncoder, PRFStimulusEncoder()])
    def test_predict(
        self,
        encoding_model: BaseStimulusEncoder,
        impulse_model: BaseImpulse,
        temporal_model: BaseScaling,
        stimulus: PRFStimulus,
        params: pd.DataFrame,
    ):
        """Test that model prediction returns correct shape.

        Tests model prediction shape for both classes and class instances.

        """
        prf_model = VonMises1DPRFModel(
            encoding_model=encoding_model,
            impulse_model=impulse_model,
            scaling_model=temporal_model,
        )

        resp = prf_model(stimulus, params)

        assert resp.shape == (params.shape[0], stimulus.design.shape[0])

    @pytest.mark.float64
    def test_predict_tuning_only(
        self,
        response_model: VonMises1DPRFTuning,
        stimulus: PRFStimulus,
        params: pd.DataFrame,
    ):
        """Test that without impulse and scaling, the model predicts the tuning profile encoded with the design.

        The stimulus design is the identity matrix, so each frame shows one angle and the encoded response is the
        tuning profile itself.

        """
        prf_model = VonMises1DPRFModel(impulse_model=None, scaling_model=None)

        resp = prf_model(stimulus, params, dtype="float64")

        np.testing.assert_allclose(resp, response_model(stimulus, params, dtype="float64"), rtol=_RTOL)

    @pytest.mark.float64
    def test_predict_matches_canonical(self, stimulus: PRFStimulus, params: pd.DataFrame):
        """Test that the model predicts the same as a canonical model with the von Mises tuning."""
        prf_model = VonMises1DPRFModel()
        canonical_model = CanonicalPRFModel(prf_model=VonMises1DPRFTuning())

        np.testing.assert_allclose(
            prf_model(stimulus, params, dtype="float64"),
            canonical_model(stimulus, params, dtype="float64"),
            rtol=_RTOL,
        )
