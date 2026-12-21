"""Von Mises density functions."""

import math
from keras import ops
from prfmodel._backend import i0e
from prfmodel.typing import Tensor


def von_mises_density(value: Tensor, mu: Tensor, kappa: Tensor) -> Tensor:
    r"""
    Calculate the density of an isotropic multivariate von Mises distribution.

    The von Mises distribution is the circular counterpart of the normal distribution: it is defined for angles
    and is periodic with period :math:`2 \pi`, so that angles that differ by a multiple of :math:`2 \pi` have the
    same density. In more than one dimension, the density is the product of independent von Mises densities with the
    same concentration `kappa` in each dimension (i.e., a distribution on the torus). This mirrors the isotropic
    :func:`~prfmodel.density.normal_density`.

    Parameters
    ----------
    value : :data:`prfmodel.typing.Tensor`
        Angles (in radians) at which to evaluate the von Mises distribution. The last axis indexes the dimensions of
        the distribution.
    mu : :data:`prfmodel.typing.Tensor`
        Mean angle (in radians) of the von Mises distribution. Must be broadcastable to the shape of `value`.
    kappa : :data:`prfmodel.typing.Tensor`
        Concentration of the von Mises distribution. Must be non-negative. Larger values give a narrower
        distribution, and zero gives the uniform distribution on the circle. Because the distribution is isotropic,
        `kappa` does not have a dimension axis and must be broadcastable to the shape of `value` without its last
        axis.

    Returns
    -------
    :data:`prfmodel.typing.Tensor`
        The von Mises density at `value` with the shape of `value` without its last axis.

    Notes
    -----
    The density of the isotropic multivariate von Mises distribution with mean :math:`\mu` and concentration
    :math:`\kappa` in :math:`k` dimensions is given by:

    .. math::

        f(x) = \frac{1}{(2 \pi I_0(\kappa))^k} e^{\kappa \sum_{d=1}^{k} \cos(x_d - \mu_d)},

    where :math:`I_0` is the modified Bessel function of the first kind of order zero. It integrates to one over
    :math:`[-\pi, \pi)^k`. For large :math:`\kappa`, it approaches a normal density with standard deviation
    :math:`\sigma = 1 / \sqrt{\kappa}`.

    Both :math:`e^{\kappa}` and :math:`I_0(\kappa)` overflow for large :math:`\kappa`. The density is therefore
    computed with the exponentially scaled Bessel function :math:`I_0^e(\kappa) = e^{-\kappa} I_0(\kappa)` as:

    .. math::

        f(x) = \frac{1}{(2 \pi I_0^e(\kappa))^k} e^{\kappa \sum_{d=1}^{k} (\cos(x_d - \mu_d) - 1)}.

    Examples
    --------
    >>> import numpy as np
    >>> from prfmodel.density import von_mises_density
    >>> value = np.zeros((4, 3, 2))   # 4 x 3 points in 2 dimensions
    >>> mu = np.array([0.0, np.pi / 2])   # shape (2,)
    >>> kappa = np.array([[1.0]])   # shape (1, 1)
    >>> dens = von_mises_density(value, mu, kappa)
    >>> print(dens.shape)
    (4, 3)

    """
    value = ops.convert_to_tensor(value)
    mu = ops.convert_to_tensor(mu, dtype=value.dtype)
    kappa = ops.convert_to_tensor(kappa, dtype=value.dtype)

    num_dims = value.shape[-1]

    # Sum of cosine distances to the mean over the dimensions of the distribution; zero at the mean
    dist = ops.sum(ops.cos(value - mu) - 1.0, axis=-1)

    # Divide by the (exponentially scaled) normalizing constant
    norm = (2 * math.pi * i0e(kappa)) ** num_dims

    return ops.exp(kappa * dist) / norm
