"""Setup for impulse model tests."""

from abc import ABC
from abc import abstractmethod
import numpy as np
import pandas as pd
import pytest
from keras import ops
from prfmodel.impulse.base import DEFAULT_RESOLUTION
from prfmodel.impulse.base import BaseImpulse
from tests.models.conftest import parametrize_dtype


class TestImpulseSetup(ABC):
    """Parameters for impulse model tests."""

    duration = 32.0
    offset = 0.0001
    resolution = 1.0
    norm: str | None = "sum"

    @pytest.fixture
    @abstractmethod
    def irf_model(self):
        """Impulse model object."""

    @pytest.fixture
    @abstractmethod
    def irf_model_default(self):
        """Impulse model object with default parameters."""

    def test_num_frames(self, irf_model: BaseImpulse):
        """Test that property num_frames is correct."""
        assert irf_model.num_frames == int(self.duration / self.resolution)

    def test_frames(self, irf_model: BaseImpulse):
        """Test that get_frames returns correct shape."""
        assert irf_model.get_frames().shape == (1, irf_model.num_frames)

    @pytest.mark.parametrize("attribute", ["duration", "offset", "resolution"])
    def test_time_axis_is_read_only(self, irf_model: BaseImpulse, attribute: str):
        """Test that the attributes defining the time axis cannot be reassigned.

        `get_frames` caches its axis per dtype and never invalidates that cache, so an attribute that
        could be reassigned would leave the model returning frames for its previous configuration.

        """
        with pytest.raises(AttributeError):
            setattr(irf_model, attribute, 2.0)

    def test_resolution_defaults_to_none(self, irf_model: BaseImpulse):
        """Test that a model without an explicit resolution is sampled every second on its own."""
        model = irf_model.__class__()

        assert model.resolution is None
        assert model.num_frames == int(model.duration / DEFAULT_RESOLUTION)
        np.testing.assert_allclose(np.diff(ops.convert_to_numpy(model.get_frames())[0]), DEFAULT_RESOLUTION)

    def test_at_resolution_resamples_a_model_without_resolution(
        self,
        irf_model: BaseImpulse,
        parameters: pd.DataFrame,
    ):
        """Test that a model without an explicit resolution is resampled as if it had been created with one.

        The original model must stay untouched, because canonical models resample the same submodel for every
        stimulus they are called with.

        """
        resolution = 1.5
        model = irf_model.__class__()
        resolved = model.at_resolution(resolution)

        assert resolved is not model
        assert resolved.resolution == resolution
        assert model.resolution is None
        assert model.at_resolution(resolution) is resolved
        np.testing.assert_allclose(np.diff(ops.convert_to_numpy(resolved.get_frames())[0]), resolution, rtol=1e-6)
        np.testing.assert_array_equal(resolved(parameters), irf_model.__class__(resolution=resolution)(parameters))

    def test_at_resolution_keeps_an_explicit_resolution(self, irf_model: BaseImpulse):
        """Test that an explicit resolution is never overridden."""
        model = irf_model.__class__(resolution=0.5)

        assert model.at_resolution(1.5) is model

    def test_norm_error(self, irf_model: BaseImpulse):
        """Test that an invalid norm argument raises an error."""
        if not self.norm:
            pytest.skip("this model does not use normalization")

        with pytest.raises(ValueError):
            irf_model.__class__(norm="test")

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"duration": 0.0}, "'duration' must be > 0"),
            ({"duration": -1.0}, "'duration' must be > 0"),
            ({"resolution": 0.0}, "'resolution' must be > 0"),
            ({"resolution": -1.0}, "'resolution' must be > 0"),
        ],
    )
    def test_time_axis_arguments_are_checked_once(self, irf_model: BaseImpulse, kwargs: dict, match: str):
        """Test that an unusable time axis is rejected at construction rather than much later.

        Checking here costs one comparison per model instead of anything per evaluation, and it names the
        argument the user actually passed. It catches cases nothing caught before: `resolution=0.0` used
        to surface as a `ZeroDivisionError` from `num_frames`, and a negative `duration` produced an empty
        `(1, 0)` frame array.

        `offset` is deliberately absent: it is unconstrained, see `test_negative_offset_*` below.

        """
        with pytest.raises(ValueError, match=match):
            irf_model.__class__(**kwargs)

    def test_response_is_zero_at_time_zero(self, irf_model: BaseImpulse, parameters: pd.DataFrame):
        """Test that the kernel carries no instantaneous response at lag 0.

        The support starts at zero, except for a model with a `shift` parameter, which moves it -- a
        negative `shift` legitimately puts mass at `t = 0`, so those units are excluded.

        """
        model = irf_model.__class__(offset=0.0, resolution=self.resolution)

        assert ops.convert_to_numpy(model.get_frames())[0, 0] == 0.0

        causal = (
            (parameters["shift"].to_numpy() >= 0.0) if "shift" in parameters.columns else np.ones(len(parameters), bool)
        )
        resp = ops.convert_to_numpy(model(parameters))

        assert causal.any(), "at least one unit should have its support at or above zero"
        assert np.all(resp[causal, 0] == 0.0)

    def test_negative_offset_is_allowed(self, irf_model: BaseImpulse, parameters: pd.DataFrame):
        """Test that a negative offset is accepted and produces a finite response.

        The densities are zero below their support rather than NaN, so frames at or below zero are a
        legitimate way to express a pure lag -- the only way to, for a model with no `shift` parameter.

        """
        model = irf_model.__class__(offset=-5.0, resolution=1.0)

        assert ops.convert_to_numpy(model.get_frames())[0, 0] == pytest.approx(-5.0)

        resp = ops.convert_to_numpy(model(parameters))

        assert np.all(np.isfinite(resp))

    def test_negative_offset_gives_the_kernel_leading_zeros(
        self,
        irf_model: BaseImpulse,
        parameters: pd.DataFrame,
    ):
        """Test that the frames at or below the model's support contribute exactly zero.

        `convolve_prf_impulse_response` treats index 0 of the kernel as lag 0, so these leading zeros are
        what turns a negative offset into a delay of `-offset / resolution` frames.

        The support starts at zero, except for a model with a `shift` parameter, which moves it -- a
        negative `shift` legitimately puts mass at a negative time.

        """
        model = irf_model.__class__(offset=-5.0, resolution=1.0)

        frames = ops.convert_to_numpy(model.get_frames())
        support_start = (
            parameters[["shift"]].to_numpy() if "shift" in parameters.columns else np.zeros((len(parameters), 1))
        )
        outside_support = frames <= support_start

        resp = ops.convert_to_numpy(model(parameters))

        assert np.all(resp[outside_support] == 0.0)
        assert np.any(resp[~outside_support] != 0.0)
        assert outside_support[:, 0].any(), "the negative offset should put at least one frame outside"

    def test_sum_normalization_ignores_the_leading_zeros(
        self,
        irf_model: BaseImpulse,
        parameters: pd.DataFrame,
    ):
        """Test that a negative offset does not change what `norm="sum"` divides by beyond truncation."""
        if not self.norm:
            pytest.skip("this model does not use normalization")

        model = irf_model.__class__(offset=-5.0, resolution=1.0, norm="sum")

        resp = ops.convert_to_numpy(model(parameters))

        # float32: the response is normalized in the model's dtype, not in float64
        np.testing.assert_allclose(resp.sum(axis=1), 1.0, rtol=1e-3)

    @parametrize_dtype
    def test_call(self, irf_model: BaseImpulse, parameters: pd.DataFrame, dtype: str):
        """Test that model response has correct shape."""
        resp = irf_model(parameters, dtype)

        assert resp.shape == (parameters.shape[0], irf_model.get_frames().shape[1])

    def test_call_default_parameters(
        self,
        irf_model: BaseImpulse,
        irf_model_default: BaseImpulse,
        parameters: pd.DataFrame,
    ):
        """Test that model with default parameters predicts correct response."""
        default_parameters = irf_model_default.default_parameters
        assert isinstance(default_parameters, dict)

        parameters_without_default = parameters.drop(columns=list(default_parameters.keys()))

        resp_without_default = irf_model_default(parameters_without_default)

        assert resp_without_default.shape == (parameters.shape[0], irf_model_default.get_frames().shape[1])

        parameters_with_default = parameters.copy()

        for key, val in default_parameters.items():
            parameters_with_default[key] = val

        assert np.all(
            ops.convert_to_numpy(resp_without_default) == ops.convert_to_numpy(irf_model(parameters_with_default)),
        )
