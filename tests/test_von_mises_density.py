"""Tests for the von Mises density function."""

import numpy as np
import pytest
from keras import ops
from scipy import integrate
from scipy import special
from scipy import stats
from prfmodel.density import normal_density
from prfmodel.density import von_mises_density

# Relative tolerance for comparisons that should hold to float precision. It allows float32 precision, because the
# JAX test job computes in float32 even when the tests request float64. Real errors in the formula or the
# normalization are many orders of magnitude larger.
_RTOL = 1e-5


def _density(value: np.ndarray, mu: np.ndarray | float, kappa: np.ndarray | float) -> np.ndarray:
    return ops.convert_to_numpy(von_mises_density(value, mu, kappa))


def _assert_close(actual: np.ndarray, desired: np.ndarray | float) -> None:
    """Assert that two densities agree relative to their values and to the peak of `desired`.

    Far from the mean of a concentrated distribution, the density is many orders of magnitude below its peak. In
    float32, it loses relative precision there and eventually underflows to zero. The absolute tolerance, relative to
    the peak, ignores these values, which do not matter for a tuning profile.

    """
    np.testing.assert_allclose(actual, desired, rtol=_RTOL, atol=_RTOL * np.abs(desired).max())


@pytest.mark.float64
class TestVonMisesDensity:
    """Tests for von_mises_density function."""

    @pytest.fixture
    def angles(self):
        """Angles on the circle with shape (num_angles, 1)."""
        return np.expand_dims(np.linspace(-np.pi, np.pi, 101), 1)

    @pytest.fixture
    def mu(self):
        """Mean angles with shape (num_units, 1, 1), so that they broadcast against the angles."""
        return np.linspace(-3.0, 3.0, 5).reshape(-1, 1, 1)

    @pytest.fixture
    def kappa(self):
        """Concentrations with shape (num_units, 1), which broadcast against the angles without their last axis."""
        return np.array([[0.1], [1.0], [5.0], [20.0], [50.0]])

    def test_von_mises_density(self, angles: np.ndarray, mu: np.ndarray, kappa: np.ndarray):
        """Test that the density matches the unscaled formula with the Bessel function from scipy."""
        dens = _density(angles, mu, kappa)

        ref = np.exp(kappa * np.cos(angles[:, 0] - mu[:, :, 0])) / (2 * np.pi * special.i0(kappa))

        assert dens.shape == (mu.shape[0], angles.shape[0])
        _assert_close(dens, ref)

    def test_von_mises_density_scipy(self):
        """Test that the density is the same as `scipy.stats.vonmises.pdf` inside its support."""
        angles = np.expand_dims(np.linspace(-3.0, 3.0, 61), 1)
        kappa = np.array([[0.5], [2.0], [10.0]])

        dens = _density(angles, np.array([0.0]), kappa)

        ref = stats.vonmises.pdf(angles[:, 0], kappa)

        _assert_close(dens, ref)

    def test_von_mises_density_scalar(self):
        """Test the density for scalar mean and concentration."""
        dens = _density(np.array([1.0]), 0.5, 2.0)

        ref = np.exp(2.0 * np.cos(0.5)) / (2 * np.pi * special.i0(2.0))

        assert dens == pytest.approx(ref, rel=_RTOL)

    @pytest.mark.parametrize("kappa", [0.0, 0.5, 5.0, 100.0])
    def test_von_mises_density_integral(self, kappa: float):
        """Test that the density integrates to one over the circle."""
        mu = 1.0

        def fun(x: float) -> float:
            return float(_density(np.array([x]), np.array([mu]), kappa))

        integ = integrate.quad(fun, -np.pi, np.pi, points=[mu])

        assert integ[0] == pytest.approx(1.0, rel=_RTOL)

    @pytest.mark.parametrize("num_dims", [1, 2, 3])
    def test_von_mises_density_uniform(self, num_dims: int):
        """Test that a concentration of zero gives the uniform density on the circle (or torus)."""
        rng = np.random.default_rng(1)
        value = rng.uniform(-np.pi, np.pi, size=(10, num_dims))
        mu = rng.uniform(-np.pi, np.pi, size=(num_dims,))

        dens = _density(value, mu, 0.0)

        _assert_close(dens, (2 * np.pi) ** -num_dims)

    def test_von_mises_density_periodic(self, angles: np.ndarray, mu: np.ndarray, kappa: np.ndarray):
        """Test that shifting the angles or the mean by multiples of 2 pi does not change the density."""
        dens = _density(angles, mu, kappa)

        _assert_close(_density(angles + 2 * np.pi, mu, kappa), dens)
        _assert_close(_density(angles, mu - 4 * np.pi, kappa), dens)

    def test_von_mises_density_wraps_around(self):
        """Test that angles close to each other across -pi and pi have a high density.

        This is the property a linear normal density lacks: a mean just below pi and an angle just above -pi are
        close on the circle, so the density there must equal the density at the same distance without wrapping.

        """
        kappa = 10.0
        dens_wrapped = _density(np.array([-np.pi + 0.1]), np.array([np.pi - 0.1]), kappa)
        dens_direct = _density(np.array([0.1]), np.array([-0.1]), kappa)

        assert dens_wrapped == pytest.approx(dens_direct, rel=_RTOL)

    def test_von_mises_density_symmetric(self, mu: np.ndarray, kappa: np.ndarray):
        """Test that the density is symmetric around the mean."""
        offsets = np.expand_dims(np.linspace(0.0, np.pi, 21), 1)

        dens_above = _density(mu[:, :, 0:1] + offsets, mu, kappa)
        dens_below = _density(mu[:, :, 0:1] - offsets, mu, kappa)

        _assert_close(dens_above, dens_below)

    def test_von_mises_density_peak_at_mean(self, angles: np.ndarray, kappa: np.ndarray):
        """Test that the density is largest at the mean."""
        dens = _density(angles, np.array([0.0]), kappa)

        assert np.all(np.argmax(dens, axis=-1) == np.argmin(np.abs(angles[:, 0])))

    def test_von_mises_density_multivariate(self):
        """Test that the multivariate density is the product of the univariate densities."""
        rng = np.random.default_rng(2)
        value = rng.uniform(-np.pi, np.pi, size=(4, 7, 2))
        mu = np.array([0.5, -1.0])
        kappa = np.array([[2.0], [0.5], [8.0], [1.0]])

        dens = _density(value, mu, kappa)

        dens_0 = _density(value[..., 0:1], mu[0:1], kappa)
        dens_1 = _density(value[..., 1:2], mu[1:2], kappa)

        assert dens.shape == (4, 7)
        _assert_close(dens, dens_0 * dens_1)

    def test_von_mises_density_approaches_normal(self):
        """Test that the density approaches a normal density with sigma = 1 / sqrt(kappa) for large kappa.

        The relative error of the approximation is of the order 1 / kappa within a few standard deviations of the
        mean. Evaluating the unscaled formula would overflow at this concentration.

        """
        kappa = 1e4
        sigma = 1.0 / np.sqrt(kappa)
        mu = np.array([0.3])
        value = np.expand_dims(np.linspace(-3 * sigma, 3 * sigma, 31) + mu[0], 1)

        dens = _density(value, mu, kappa)
        ref = ops.convert_to_numpy(normal_density(value, mu, sigma))

        assert np.all(np.isfinite(dens))
        np.testing.assert_allclose(dens, ref, rtol=1e-3)


def test_von_mises_density_large_kappa_is_finite():
    """Test that very large concentrations do not overflow in the default float precision."""
    kappa = np.array([[1e3], [1e5]], dtype="float32")
    value = np.expand_dims(np.linspace(-np.pi, np.pi, 11, dtype="float32"), 1)

    dens = _density(value, np.array([0.0], dtype="float32"), kappa)

    assert np.all(np.isfinite(dens))
    # The peak at the mean is approximately the peak of a normal density with sigma = 1 / sqrt(kappa)
    np.testing.assert_allclose(dens[:, 5], np.sqrt(kappa[:, 0] / (2 * np.pi)), rtol=1e-3)
