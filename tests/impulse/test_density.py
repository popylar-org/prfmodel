"""Tests for density functions."""

from functools import partial
from itertools import product
import numpy as np
import pytest
from keras import ops
from scipy import differentiate
from scipy import integrate
from scipy import special
from scipy import stats
from prfmodel.density import derivative_gamma_density
from prfmodel.density import gamma_density
from prfmodel.density import shifted_gamma_density
from prfmodel.exceptions import ShapeMismatchError


class TestGammaDensitySetup:
    """Setup for testing gamma density functions."""

    duration = 32.0
    offset = 0.0001
    resolution = 0.1

    @pytest.fixture
    def frames(self):
        """Time frames."""
        # Frames must have shape (n, 1)
        return np.expand_dims(np.linspace(self.offset, self.duration, int(self.duration / self.resolution)), 0)

    @pytest.fixture
    def parameter_range(self):
        """Range of shape and scale parameters."""
        return np.round(np.linspace(0.1, 5.0, 5), 2)

    @pytest.fixture
    def shift_parameter_range(self):
        """Range for shift parameter."""
        return np.linspace(-5, 5, num=5)

    @staticmethod
    def _calc_gamma_pdf(
        x: np.ndarray,
        shape: float | np.ndarray,
        scale: float | np.ndarray,
        shift: float | np.ndarray = 0.0,
    ) -> np.ndarray:
        return stats.gamma.pdf(x, a=shape, loc=shift, scale=scale)


@pytest.mark.float64
class TestGammaDensity(TestGammaDensitySetup):
    """Tests for gamma_density function."""

    @pytest.fixture
    def parameters(self, parameter_range: np.ndarray):
        """Shape and scale parameter combinations."""
        return np.array(list(product(parameter_range, parameter_range)))

    def test_gamma_density(self, frames: np.ndarray, parameters: np.ndarray):
        """
        Test that gamma density is the same as `scipy.stats.gamma.pdf`.

        Argument `parameters` is a two-dimensional array where the first column is the shape and the second column
        the scale parameter of each parameter combination.

        """
        # Parameters must have shape (n, 1)
        shape = np.expand_dims(parameters[:, 0], 1)
        scale = np.expand_dims(parameters[:, 1], 1)

        resp = ops.convert_to_numpy(gamma_density(frames, shape, scale))

        ref = self._calc_gamma_pdf(frames, shape, scale)

        np.testing.assert_allclose(resp, ref, rtol=1e-11, atol=1e-14)

    def test_gamma_density_scalar(self):
        """Test that gamma density is the same as `scipy.stats.gamma.pdf` for scalar inputs."""
        # Zero-dimensional float64 arrays, because Python floats are converted to `keras.config.floatx()` (float32).
        # NumPy scalars (`np.float64`) are not enough: they subclass `float`, and the torch backend converts them
        # to float32 as well.
        frames = np.array(1.0)
        shape = np.array(2.0)
        scale = np.array(1.0)

        resp = ops.convert_to_numpy(gamma_density(frames, shape, scale))

        ref = self._calc_gamma_pdf(frames, shape, scale)

        assert resp.dtype == np.float64
        np.testing.assert_allclose(resp, ref, rtol=1e-11, atol=1e-14)

    def test_gamma_density_integral(self):
        """Test that the integral of normalized density is 1."""
        integ = integrate.quad(gamma_density, 0, np.inf, args=(2.0, 1.0, True))

        assert integ[0] == pytest.approx(1.0)

    def test_gamma_density_unnormalized(self, frames: np.ndarray):
        """Test that the normalized density is equal to the unnormalized density times the normalizing constant."""
        shape = np.array([[2.0]])
        scale = np.array([[1.0]])
        dens_norm = ops.convert_to_numpy(gamma_density(frames, shape, scale))
        dens_unnorm = ops.convert_to_numpy(gamma_density(frames, shape, scale, norm=False))

        assert np.all(dens_norm == dens_unnorm / (scale**shape * special.gamma(shape)))

    def test_values_shape_value_error(self):
        """Test that values with the wrong shape raise an error."""
        frames = np.ones((3,))
        shape = np.array([[1.0, 2.0]])
        scale = np.array([[1.0, 1.0]])

        with pytest.raises(ValueError):
            gamma_density(frames, shape, scale)

        frames = np.ones((3, 1))

        with pytest.raises(ValueError):
            gamma_density(frames, shape, scale)

        frames = np.ones((1, 3, 1))

        with pytest.raises(ValueError):
            gamma_density(frames, shape, scale)

    def test_values_outside_the_support_are_zero(self):
        """Test that the density is zero at and below zero, as `scipy.stats.gamma.pdf` is.

        The gamma distribution is supported on the positive reals, so the density is a total function
        with a value of zero below its support. Evaluating the log-density naively gives NaN there
        instead, which is why `_mask_nonpositive` substitutes and discards.

        """
        frames = np.array([[-3.0, -1.0, 0.0, 0.5, 2.0, 7.0]])
        shape = np.array([[2.0], [4.0]])
        scale = np.array([[1.0], [1.5]])

        dens = ops.convert_to_numpy(gamma_density(frames, shape, scale))

        np.testing.assert_allclose(dens, self._calc_gamma_pdf(frames, shape, scale), atol=1e-7)
        assert not np.any(np.isnan(dens))
        assert np.all(dens[:, :3] == 0.0)

    def test_shape_shape_value_error(self, frames: np.ndarray):
        """Test that shape parameters with the wrong shape raise an error."""
        shape = np.ones((3,))
        scale = np.ones((3, 1))

        with pytest.raises(ValueError):
            gamma_density(frames, shape, scale)

        shape = np.ones((1, 3))

        with pytest.raises(ValueError):
            gamma_density(frames, shape, scale)

        shape = np.ones((3, 1, 1))

        with pytest.raises(ValueError):
            gamma_density(frames, shape, scale)

    def test_shape_negative_is_finite_and_meaningless(self, frames: np.ndarray):
        """Test that a negative shape parameter neither raises nor produces NaN.

        Unlike a negative value or scale, a negative shape does not take a logarithm of a negative number:
        the density evaluates to `exp((shape - 1) * log(value) - value / scale - gammaln(shape))`, which is
        finite for a negative non-integer shape and zero at a pole. There is therefore nothing downstream
        that can detect it, which is why `BaseImpulse._check_parameter_values` guards `delay` on the facade
        rather than relying on a NaN surfacing in the loss.

        """
        shape = np.array([[-1.5], [2.0]])
        scale = np.array([[1.0], [1.0]])

        dens = ops.convert_to_numpy(gamma_density(frames, shape, scale))

        assert np.all(np.isfinite(dens))

    def test_scale_shape_value_error(self, frames: np.ndarray):
        """Test that scale parameters with the wrong shape raise an error."""
        shape = np.ones((3, 1))
        scale = np.ones((3,))

        with pytest.raises(ValueError):
            gamma_density(frames, shape, scale)

        scale = np.ones((1, 3))

        with pytest.raises(ValueError):
            gamma_density(frames, shape, scale)

        scale = np.ones((3, 1, 1))

        with pytest.raises(ValueError):
            gamma_density(frames, shape, scale)

    def test_scale_negative_returns_nan(self, frames: np.ndarray):
        """Test that negative scale parameters produce NaN rather than raising.

        See `test_values_negative_returns_nan` for why the domain is not checked.

        """
        shape = np.array([[1.0], [2.0]])
        scale = np.array([[-1.0], [1.0]])

        dens = ops.convert_to_numpy(gamma_density(frames, shape, scale))

        assert np.all(np.isnan(dens[0]))
        assert not np.any(np.isnan(dens[1]))

    def test_heterogeneous_shape_error(self, frames: np.ndarray):
        """Test that parameters with different shapes raise an error."""
        shape = np.ones((3, 1))
        scale = np.ones((2, 1))

        with pytest.raises(ShapeMismatchError):
            gamma_density(frames, shape, scale)


@pytest.mark.float64
class TestShiftedGammaDensity(TestGammaDensitySetup):
    """Tests for shifted_gamma_density function."""

    @pytest.fixture
    def parameters(self, parameter_range: np.ndarray, shift_parameter_range: np.ndarray):
        """Shape, scale, and shift parameter combinations."""
        return np.array(list(product(parameter_range, parameter_range, shift_parameter_range)))

    def test_shifted_gamma_density(self, frames: np.ndarray, parameters: np.ndarray):
        """
        Test that shifted gamma density is the same as `scipy.stats.gamma.pdf`.

        Argument `parameters` is a three-dimensional array where the first column is the shape, the second column
        the scale parameter, and the third columnt the shift parameter of each parameter combination.

        """
        # Parameters must have shape (n, 1)
        shape = np.expand_dims(parameters[:, 0], 1)
        scale = np.expand_dims(parameters[:, 1], 1)
        shift = np.expand_dims(parameters[:, 2], 1)

        resp = ops.convert_to_numpy(shifted_gamma_density(frames, shape, scale, shift))

        ref = self._calc_gamma_pdf(frames, shape, scale, shift)

        np.testing.assert_allclose(resp, ref, rtol=1e-11, atol=1e-14)

    def test_shifted_gamma_density_scalar(self):
        """Test that shifted gamma density is the same as `scipy.stats.gamma.pdf` for scalar inputs."""
        # Zero-dimensional float64 arrays, because Python floats are converted to `keras.config.floatx()` (float32).
        # NumPy scalars (`np.float64`) are not enough: they subclass `float`, and the torch backend converts them
        # to float32 as well.
        frames = np.array(1.0)
        shape = np.array(2.0)
        scale = np.array(1.0)
        shift = np.array(2.0)

        resp = ops.convert_to_numpy(shifted_gamma_density(frames, shape, scale, shift))

        ref = self._calc_gamma_pdf(frames, shape, scale, shift)

        assert resp.dtype == np.float64
        np.testing.assert_allclose(resp, ref, rtol=1e-11, atol=1e-14)

    def test_shift_shape_value_error(self, frames: np.ndarray):
        """Test that shift parameters with the wrong shape raise an error."""
        shape = np.ones((3, 1))
        scale = np.ones((3, 1))
        shift = np.ones((3,))

        with pytest.raises(ValueError):
            shifted_gamma_density(frames, shape, scale, shift)

        shift = np.ones((1, 3))

        with pytest.raises(ValueError):
            shifted_gamma_density(frames, shape, scale, shift)

        shift = np.ones((3, 1, 1))

        with pytest.raises(ValueError):
            shifted_gamma_density(frames, shape, scale, shift)

    def test_heterogeneous_shape_error(self, frames: np.ndarray):
        """Test that parameters with different shapes raise an error."""
        shape = np.ones((3, 1))
        shape = np.ones((3, 1))
        scale = np.ones((3, 1))
        shift = np.ones((2, 1))

        with pytest.raises(ShapeMismatchError):
            shifted_gamma_density(frames, shape, scale, shift)


@pytest.mark.float64
class TestDerivativeGammaDensity(TestGammaDensitySetup):
    """Tests for derivative_gamma_density function."""

    @pytest.fixture
    def parameters(self, parameter_range: np.ndarray):
        """Shape and scale parameter combinations."""
        return np.array(list(product(parameter_range, parameter_range)))

    def test_derivative_gamma_density(self, frames: np.ndarray, parameters: np.ndarray):
        """
        Test that the derivative gamma density is close to the approximate derivative from scipy.

        Note that the approximate derivative is unstable at the first time frame, so we omit it for testing.

        """
        # Parameters must have shape (n, 1)
        shape = np.expand_dims(parameters[:, 0], 1)
        scale = np.expand_dims(parameters[:, 1], 1)

        frames = frames[:, 1:]  # Don't compare at first frame because non-analytic derivative is not stable

        resp = ops.convert_to_numpy(derivative_gamma_density(frames, shape, scale)).squeeze()

        frames = frames.squeeze()  # Omit first dimension for approximate derivative

        # Calc the approximate derivative for each parameter combination
        ref = np.array(
            [
                differentiate.derivative(partial(self._calc_gamma_pdf, shape=p[0], scale=p[1]), frames).df
                for p in parameters
            ],
        )

        assert np.all(np.isclose(resp, ref))
