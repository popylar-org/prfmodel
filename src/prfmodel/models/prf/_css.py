"""Compressive spatial summation (CSS) population receptive field models."""

from typing import TYPE_CHECKING
import numpy as np
import pandas as pd
from prfmodel._docstring import doc
from prfmodel.impulse import DerivativeTwoGammaImpulse
from prfmodel.impulse.base import BaseImpulse
from prfmodel.models.compression import CompressiveEncoder
from prfmodel.regressors.base import BaseRegressors
from prfmodel.scaling import BaselineAmplitude
from prfmodel.scaling.base import BaseScaling
from ._gaussian import Gaussian1DPRFModel
from ._gaussian import Gaussian2DPRFModel
from ._stimulus_encoding import PRFStimulusEncoder

if TYPE_CHECKING:
    from prfmodel.models.base import BaseStimulusEncoder


@doc
class Gaussian1DCSSPRFModel(Gaussian1DPRFModel):
    """
    One-dimensional Gaussian population receptive field model with compressive spatial summation (CSS).

    This is a generic class that combines a 1D Gaussian population receptive field, impulse,
    and scaling model response. In contrast to :class:`~prfmodel.models.prf.Gaussian1DPRFModel`, it
    encodes the stimulus response using compressive spatial summation (see
    :class:`~prfmodel.models.compression.CompressiveEncoder`).

    Parameters
    ----------
    %(model_impulse)s
    %(model_scaling)s
    %(model_regressors)s

    Notes
    -----
    %(gaussian_norm_note)s

    The canonical CSS model follows the following steps [1]_:

    1. The 1D Gaussian population receptive field response model makes a prediction for the stimulus grid.
    2. The encoding model encodes the neuron population response with the stimulus design and applies compressive
        spatial summation.
    3. An impulse model generates an impulse response.
    4. The encoded neuron population response is convolved with the impulse response.
    5. The scaling model modifies the convolved response.
    6. The regressors model (optional) adds a linear combination of fixed regressors to the scaled response.

    The gain factor of the CSS model in [1]_ is the ``amplitude`` of the scaling model, so the encoding model has no
    separate gain parameter.

    Although CSS was introduced for the visual field, the 1D model applies the same compression to any 1D stimulus
    dimension, such as log numerosity or log sound frequency.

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
         - Center of the Gaussian.
       * - ``sigma``
         - pRF
         - Standard deviation of the Gaussian.
       * - ``n``
         - Encoding
         - Compression exponent (must be > 0).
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

    References
    ----------
    .. [1] Kay, K. N., Winawer, J., Mezer, A., & Wandell, B. A. (2013). Compressive spatial summation in human visual
        cortex. Journal of Neurophysiology, 110(2), 481-494. https://doi.org/10.1152/jn.00105.2013


    Examples
    --------
    Predict a model response for a 1D log numerosity stimulus.

    >>> import pandas as pd
    >>> from prfmodel.examples import load_1d_prf_lognumerosity_stimulus
    >>> stimulus = load_1d_prf_lognumerosity_stimulus()
    >>> model = Gaussian1DCSSPRFModel()
    >>> # Define all model parameters for 3 units
    >>> params = pd.DataFrame({
    ...     # Gaussian parameters
    ...     "mu": [0.0, 1.0, 0.0],
    ...     "sigma": [1.0, 1.5, 2.0],
    ...     # CSS parameters
    ...     "n": [0.5, 0.5, 0.5],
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
    (3, 182)

    """

    def __init__(
        self,
        impulse_model: BaseImpulse | type[BaseImpulse] | None = DerivativeTwoGammaImpulse,
        scaling_model: BaseScaling | type[BaseScaling] | None = BaselineAmplitude,
        regressors_model: BaseRegressors | list[BaseRegressors] | None = None,
    ):
        compressive_encoder: BaseStimulusEncoder = CompressiveEncoder(
            encoding_model=PRFStimulusEncoder(),
        )
        super().__init__(
            encoding_model=compressive_encoder,
            impulse_model=impulse_model,
            scaling_model=scaling_model,
            regressors_model=regressors_model,
        )


@doc
class Gaussian2DCSSPRFModel(Gaussian2DPRFModel):
    """
    Two-dimensional isotropic Gaussian population receptive field model with compressive spatial summation (CSS).

    This is a generic class that combines a 2D isotropic Gaussian population receptive field, impulse,
    and scaling model response. In contrast to :class:`~prfmodel.models.prf.Gaussian2DPRFModel`, it
    encodes the stimulus response using compressive spatial summation (see
    :class:`~prfmodel.models.compression.CompressiveEncoder`).

    Parameters
    ----------
    %(model_impulse)s
    %(model_scaling)s
    %(model_regressors)s

    Notes
    -----
    %(gaussian_norm_note)s

    The canonical CSS model follows the following steps [1]_:

    1. The 2D Gaussian population receptive field response model makes a prediction for the stimulus grid.
    2. The encoding model encodes the neuron populationresponse with the stimulus design and applies compressive
        spatial summation.
    3. An impulse model generates an impulse response.
    4. The encoded neuron population response is convolved with the impulse response.
    5. The scaling model modifies the convolved response.
    6. The regressors model (optional) adds a linear combination of fixed regressors to the scaled response.

    The gain factor of the CSS model in [1]_ is the ``amplitude`` of the scaling model, so the encoding model has no
    separate gain parameter.

    Using the default impulse and scaling models, the following columns are expected in the
    :class:`pandas.DataFrame` passed as the ``parameters`` argument to :meth:`__call__`:

    .. list-table::
       :header-rows: 1
       :widths: 20 12 53

       * - Parameter
         - Model
         - Description
       * - ``mu_x``
         - pRF
         - x-coordinate of the Gaussian center.
       * - ``mu_y``
         - pRF
         - y-coordinate of the Gaussian center.
       * - ``sigma``
         - pRF
         - Standard deviation of the isotropic Gaussian.
       * - ``n``
         - Encoding
         - Compression exponent (must be > 0).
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

    References
    ----------
    .. [1] Kay, K. N., Winawer, J., Mezer, A., & Wandell, B. A. (2013). Compressive spatial summation in human visual
        cortex. Journal of Neurophysiology, 110(2), 481-494. https://doi.org/10.1152/jn.00105.2013


    Examples
    --------
    Predict a model response for multiple units.

    >>> import pandas as pd
    >>> from prfmodel.examples import load_2d_prf_bar_stimulus
    >>> stimulus = load_2d_prf_bar_stimulus()
    >>> model = Gaussian2DCSSPRFModel()
    >>> # Define all model parameters for 3 units
    >>> params = pd.DataFrame({
    ...     # Gaussian parameters
    ...     "mu_x": [0.0, 1.0, 0.0],
    ...     "mu_y": [1.0, 0.0, 0.0],
    ...     "sigma": [1.0, 1.5, 2.0],
    ...     # CSS parameters
    ...     "n": [0.5, 0.5, 0.5],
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
    (3, 170)

    """

    def __init__(
        self,
        impulse_model: BaseImpulse | type[BaseImpulse] | None = DerivativeTwoGammaImpulse,
        scaling_model: BaseScaling | type[BaseScaling] | None = BaselineAmplitude,
        regressors_model: BaseRegressors | list[BaseRegressors] | None = None,
    ):
        compressive_encoder: BaseStimulusEncoder = CompressiveEncoder(
            encoding_model=PRFStimulusEncoder(),
        )
        super().__init__(
            encoding_model=compressive_encoder,
            impulse_model=impulse_model,
            scaling_model=scaling_model,
            regressors_model=regressors_model,
        )


def init_css_from_gaussian(gaussian_params: pd.DataFrame, n: float = 0.5) -> pd.DataFrame:
    """
    Initialize compressive spatial summation parameters from fitted Gaussian parameters.

    Converts the output of a fitted :class:`~prfmodel.models.prf.Gaussian1DPRFModel` or
    :class:`~prfmodel.models.prf.Gaussian2DPRFModel` into starting parameters for a
    :class:`~prfmodel.models.prf.Gaussian1DCSSPRFModel` or :class:`~prfmodel.models.prf.Gaussian2DCSSPRFModel`,
    respectively.

    Parameters
    ----------
    gaussian_params : pandas.DataFrame
        DataFrame of fitted parameters from a :class:`~prfmodel.models.prf.Gaussian1DPRFModel` or
        :class:`~prfmodel.models.prf.Gaussian2DPRFModel`.
    n : float, default=0.5
        Compression exponent parameter for the :class:`~prfmodel.models.compression.CompressiveEncoder`. Must be > 0.

    Returns
    -------
    pandas.DataFrame
        DataFrame with one additional column: ``n``.

    Raises
    ------
    ValueError
        If ``n`` <= 0 or not finite.

    Examples
    --------
    >>> import pandas as pd
    >>> gaussian_params = pd.DataFrame({
    ...     "mu_x": [0.0, 1.0],
    ...     "mu_y": [0.0, -1.0],
    ...     "sigma": [1.0, 2.0],
    ...     "baseline": [0.0, 0.1],
    ...     "amplitude": [1.0, -1.0],
    ... })
    >>> css_params = init_css_from_gaussian(gaussian_params, n=0.5)
    >>> print(sorted(css_params.columns.tolist()))
    ['amplitude', 'baseline', 'mu_x', 'mu_y', 'n', 'sigma']

    """
    if not np.isfinite(n):
        msg = "'n' must be finite."
        raise ValueError(msg)
    if n <= 0:
        msg = f"'n' must be > 0 but is {n}"
        raise ValueError(msg)

    css_params = gaussian_params.copy()
    css_params["n"] = n

    return css_params
