"""Von Mises response models."""

from prfmodel._docstring import doc
from prfmodel.density import von_mises_density
from prfmodel.impulse import DerivativeTwoGammaImpulse
from prfmodel.impulse.base import BaseImpulse
from prfmodel.models.base import BaseStimulusEncoder
from prfmodel.models.base import BaseTuning
from prfmodel.regressors.base import BaseRegressors
from prfmodel.scaling import BaselineAmplitude
from prfmodel.scaling.base import BaseScaling
from prfmodel.stimuli import PRFStimulus
from prfmodel.stimuli import PRFStimulusTensors
from prfmodel.typing import Tensor
from prfmodel.utils import TensorFrame
from ._gaussian import _check_gaussian_args
from ._gaussian import _expand_gaussian_args
from ._stimulus_encoding import PRFStimulusEncoder
from .canonical import CanonicalPRFModel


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


@doc
class VonMises1DPRFModel(CanonicalPRFModel):
    r"""
    One-dimensional von Mises population receptive field (pRF) model for circular stimulus dimensions.

    This class combines a 1D von Mises pRF, impulse, scaling, and regressors model response. Use it instead of
    :class:`Gaussian1DPRFModel` when the stimulus dimension wraps around, such as polar angle or motion direction.

    Parameters
    ----------
    %(model_encoding_prf)s
    %(model_impulse)s
    %(model_scaling)s
    %(model_regressors)s

    Notes
    -----
    This model uses a proper von Mises density that is normalized so that it integrates to one over the circle, like
    the Gaussian pRF models normalize by their volume. See :doc:`Important details </important_details>`.

    The stimulus grid must be in radians. See :class:`VonMises1DPRFTuning` for details on the tuning profile.

    The canonical model follows the following steps:

    1. The 1D von Mises pRF tuning model makes a prediction for the stimulus grid.
    2. The encoding model encodes the tuning profile with the stimulus design.
    3. The encoded response is convolved with an impulse response (optional).
    4. The scaling model modifies the convolved response (optional).
    5. The regressors model adds a linear combination of fixed regressors to the scaled response (optional).

    Using the default impulse and scaling models, the following columns are expected in the
    :class:`pandas.DataFrame` passed as the ``parameters`` argument to :meth:`__call__`:

    .. list-table::
       :header-rows: 1
       :widths: 20 12 53

       * - Parameter
         - Model
         - Description
       * - ``mu``
         - pRF
         - Preferred angle of the von Mises distribution (in radians).
       * - ``kappa``
         - pRF
         - Concentration of the von Mises distribution (non-negative; larger is narrower).
       * - ``delay``
         - Impulse
         - Mean time of the positive gamma component (in seconds; optional).
       * - ``dispersion``
         - Impulse
         - Scale parameter of the positive gamma component (optional).
       * - ``undershoot``
         - Impulse
         - Mean time of the negative gamma component (in seconds; optional).
       * - ``u_dispersion``
         - Impulse
         - Scale parameter of the negative gamma component (optional).
       * - ``ratio``
         - Impulse
         - Weight of the negative gamma component (optional).
       * - ``weight_deriv``
         - Impulse
         - Weight of the derivative component.
       * - ``baseline``
         - Scaling
         - Additive constant.
       * - ``amplitude``
         - Scaling
         - Multiplicative scale factor.

    Examples
    --------
    Predict a model response for a 1D stimulus of motion directions.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from prfmodel.stimuli import PRFStimulus
    >>> directions = np.linspace(-np.pi, np.pi, 16, endpoint=False)
    >>> stimulus = PRFStimulus(
    ...     design=np.tile(np.eye(16), (4, 1)),  # each direction is shown once per block, 4 blocks
    ...     grid=np.expand_dims(directions, 1),
    ...     frame_duration=1.0,
    ... )
    >>> model = VonMises1DPRFModel()
    >>> # Define all model parameters for 3 units
    >>> params = pd.DataFrame({
    ...     # Von Mises parameters
    ...     "mu": [0.0, np.pi / 2, -3.0],
    ...     "kappa": [1.0, 5.0, 20.0],
    ...     # Impulse model parameters (delay, dispersion, undershoot, u_dispersion,
    ...     # and ratio use the default Glover HRF parameters)
    ...     "weight_deriv": [0.5, 0.5, 0.5],
    ...     # Scaling model parameters
    ...     "baseline": [0.1, -0.1, 0.5],
    ...     "amplitude": [-2.0, 1.2, 0.1],
    ... })
    >>> # Predict model response
    >>> resp = model(stimulus, params)
    >>> print(resp.shape)  # (num_units, num_frames)
    (3, 64)

    """

    def __init__(
        self,
        encoding_model: BaseStimulusEncoder | type[BaseStimulusEncoder] = PRFStimulusEncoder,
        impulse_model: BaseImpulse | type[BaseImpulse] | None = DerivativeTwoGammaImpulse,
        scaling_model: BaseScaling | type[BaseScaling] | None = BaselineAmplitude,
        regressors_model: BaseRegressors | list[BaseRegressors] | None = None,
    ):
        super().__init__(
            prf_model=VonMises1DPRFTuning(),
            encoding_model=encoding_model,
            impulse_model=impulse_model,
            scaling_model=scaling_model,
            regressors_model=regressors_model,
        )
