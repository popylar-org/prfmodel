"""Von Mises response models."""

from prfmodel._docstring import doc
from prfmodel.density import von_mises_density
from prfmodel.models.base import BaseTuning
from prfmodel.stimuli import PRFStimulus
from prfmodel.stimuli import PRFStimulusTensors
from prfmodel.typing import Tensor
from prfmodel.utils import TensorFrame
from ._gaussian import _check_gaussian_args
from ._gaussian import _expand_gaussian_args


class VonMises1DPRFTuning(BaseTuning[PRFStimulus, PRFStimulusTensors]):
    r"""
    One-dimensional von Mises neuron population receptive field tuning model for circular stimulus dimensions.

    Predicts a neuron population tuning profile to a 1D stimulus grid whose coordinates are angles in radians, such as
    polar angle or motion direction. Unlike :class:`Gaussian1DPRFTuning`, the profile is periodic with period
    :math:`2 \pi`: it wraps around, so that a unit tuned to an angle just below :math:`\pi` also responds to angles just
    above :math:`-\pi`. The model has two parameters: `mu` for the preferred angle and `kappa` for the concentration
    of the von Mises distribution.

    Notes
    -----
    This model predicts a proper von Mises density that is normalized so that it integrates to one over the circle,
    like the Gaussian tuning models (see :doc:`Important details </important_details>`).

    Larger values of `kappa` give narrower tuning, and `kappa` equal to zero gives a flat tuning profile. For large
    `kappa`, the profile approaches a Gaussian with standard deviation :math:`\sigma = 1 / \sqrt{\kappa}`. `kappa`
    should be non-negative.

    For stimulus dimensions with a period other than :math:`2 \pi`, scale the grid to radians first. For example,
    orientation has a period of :math:`\pi`, so its angles are doubled.

    Examples
    --------
    Predict a tuning profile for a 1D stimulus grid of motion directions.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from prfmodel.stimuli import PRFStimulus
    >>> directions = np.linspace(-np.pi, np.pi, 16, endpoint=False)
    >>> stimulus = PRFStimulus(
    ...     design=np.eye(16),
    ...     grid=np.expand_dims(directions, 1),
    ...     frame_duration=1.0,
    ... )
    >>> params = pd.DataFrame({
    ...     "mu": [0.0, np.pi / 2, -3.0],
    ...     "kappa": [1.0, 5.0, 20.0],
    ... })
    >>> model = VonMises1DPRFTuning()
    >>> resp = model(stimulus, params)
    >>> print(resp.shape)  # (num_units, num_coordinates)
    (3, 16)
    """

    @property
    def parameter_names(self) -> list[str]:
        """Names of parameters used by the model: `mu` and `kappa`."""
        return ["mu", "kappa"]

    @doc
    def call(self, stimulus: PRFStimulusTensors, parameters: TensorFrame) -> Tensor:
        """
        Predict the model tuning profile for a stimulus with a 1D grid of angles.

        Parameters
        ----------
        %(stimulus_prf_tensors)s
        %(parameters_tensors)s

        Returns
        -------
        Tensor
            Model predictions of shape `(num_units, num_coordinates)` and dtype `dtype`.
            `num_units` is the number of rows in `parameters` and `num_coordinates` is the size of the
            stimulus grid dimension.

        """
        grid = stimulus.grid
        mu = parameters[["mu"]]
        kappa = parameters[["kappa"]]

        # The von Mises arguments have the same shapes as the Gaussian ones, with kappa in place of sigma
        _check_gaussian_args(grid, mu, kappa)
        grid, mu, kappa = _expand_gaussian_args(grid, mu, kappa)

        return von_mises_density(grid, mu, kappa)
