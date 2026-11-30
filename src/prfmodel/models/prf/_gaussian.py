"""Gaussian response models."""

import numpy as np
import pandas as pd
from keras import ops
from prfmodel._docstring import doc
from prfmodel.density import normal_density
from prfmodel.exceptions import ShapeError
from prfmodel.exceptions import ShapeMismatchError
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
from prfmodel.utils import _EXPECTED_NDIM
from prfmodel.utils import TensorFrame
from ._stimulus_encoding import PRFStimulusEncoder
from .canonical import CanonicalPRFModel


def _check_gaussian_args(grid: Tensor, mu: Tensor, sigma: Tensor) -> None:
    num_grid_axes = len(grid.shape[:-1])
    last_dim = grid.shape[-1]
    if num_grid_axes != last_dim:
        msg = f"Number of grid axes {num_grid_axes} does not match last grid dimension {last_dim}"
        raise ValueError(msg)

    if len(mu.shape) < _EXPECTED_NDIM:
        raise ShapeError("mu", mu.shape, f"must have at least {_EXPECTED_NDIM} dimensions")  # noqa: EM101 (exception literal)

    if len(sigma.shape) < _EXPECTED_NDIM:
        raise ShapeError("sigma", sigma.shape, f"must have at least {_EXPECTED_NDIM} dimensions")  # noqa: EM101 (exception literal)

    if grid.shape[-1] != mu.shape[-1]:
        raise ShapeMismatchError("grid", grid.shape, "mu", mu.shape)  # noqa: EM101 (exception literal)

    if mu.shape[0] != sigma.shape[0]:
        raise ShapeMismatchError("mu", mu.shape, "sigma", sigma.shape)  # noqa: EM101 (exception literal)


def _expand_gaussian_args(grid: Tensor, mu: Tensor, sigma: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    # Expand mu to same shape as grid: (num_units, ..., grid.shape[-1])
    mu_expand = tuple(range(1, grid.shape[-1] + 1))
    # Expand sigma to same shape as grid but omit last grid dimension
    sigma_expand = mu_expand[:-1]

    mu = ops.expand_dims(mu, axis=mu_expand)
    sigma = ops.expand_dims(sigma, axis=sigma_expand)
    # Add new first dimension to grid corresponding to num_units
    grid = ops.expand_dims(grid, axis=0)

    return grid, mu, sigma


def predict_gaussian_response(grid: Tensor, mu: Tensor, sigma: Tensor) -> Tensor:
    """
    Predict an isotropic Gaussian population receptive field (pRF) response.

    The dimensionality of the Gaussian depends on the number of dimensions of `grid` and `mu`. All dimensions have
    the same size `sigma`.

    Parameters
    ----------
    grid : :data:`prfmodel.typing.Tensor`
        Stimulus grid for which to make predictions.
    mu : :data:`prfmodel.typing.Tensor`
        Centroid of the population receptive field. Must have at least two dimensions.
        The first dimension corresponds to the number of units.
        The second dimension corresponds to the number of grid dimensions and must match the size of the
        last `grid` dimension. Its order must match the order of the last `grid` dimension, that is,
        `mu[:, i]` is paired with `grid[..., i]`. For a 2D grid built as described in
        :class:`~prfmodel.stimuli.PRFStimulus`, this means `mu[:, 0]` is the vertical (`y`) centre and
        `mu[:, 1]` the horizontal (`x`) centre.
    sigma : :data:`prfmodel.typing.Tensor`
        Size of the population receptive field. Must have at least two dimensions.
        The first dimension corresponds to the number of units,
        and its size must match the size of the first `mu` dimension.
        The second dimension must have size one (because all Gaussian dimensions have the same size).

    Returns
    -------
    :data:`prfmodel.typing.Tensor`
        The predicted Gaussian pRF response with shape (num_units, ...)
        where `...` corresponds to the dimensions of the Gaussian.

    Notes
    -----
    This function predicts a proper Gaussian density that is normalized by its volume.
    This differs from other Gaussian pRF model implementations. See :doc:`Important details </important_details>`
    for details.

    Raises
    ------
    ShapeMismatchError
        If `mu` and `sigma` have batch (first) dimensions with different sizes, or if the grid and mu dimensions
        do not match.
    ShapeError
        If `mu` or `sigma` have less than two dimensions.
    ValueError
        If the grid's spatial axes count does not match its last-dimension value.

    Examples
    --------
    Predict a 2D Gaussian response.

    >>> import numpy as np
    >>> # Define a 2D grid; y comes first to match the row-major design axes
    >>> num_x, num_y = 10, 6
    >>> x = np.linspace(-3, 3, num_x)
    >>> y = np.linspace(-4, 4, num_y)
    >>> xv, yv = np.meshgrid(x, y)
    >>> grid = np.stack((yv, xv), axis=-1)  # shape (6, 10, 2)
    >>> # Define 2D centroids of Gaussian for 3 units
    >>> mu = np.array([  # shape (3, 2), first column y, second column x
    ...     [0.0, 1.0],
    ...     [1.0, 0.0],
    ...     [0.0, 0.0],
    ... ])
    >>> # Define size of Gaussian for 3 units
    >>> sigma = np.array([[1.0], [1.5], [2.0]])  # shape (3, 1)
    >>> resp = predict_gaussian_response(grid, mu, sigma)
    >>> print(resp.shape)  # (num_units, num_y, num_x)
    (3, 6, 10)

    """
    grid = ops.convert_to_tensor(grid)
    mu = ops.convert_to_tensor(mu)
    sigma = ops.convert_to_tensor(sigma)

    _check_gaussian_args(grid, mu, sigma)

    # Expand axes to enable keras.ops autocasting
    grid, mu, sigma = _expand_gaussian_args(grid, mu, sigma)

    return normal_density(grid, mu, sigma)


class Gaussian2DPRFTuning(BaseTuning[PRFStimulus, PRFStimulusTensors]):
    """
    Two-dimensional isotropic Gaussian neuron population receptive field tuning model.

    Predicts a neuron population tuning profile to a 2D stimulus grid.
    The model has three parameters: `mu_y` and `mu_x` for the center and `sigma` for the width of the Gaussian.

    Notes
    -----
    This model predicts a proper Gaussian density that is normalized by its volume (so that it integrates to one).
    This differs from other Gaussian pRF model implementations. See :doc:`Important details </important_details>`.

    Examples
    --------
    Predict a tuning profile for a 2D stimulus grid.

    >>> import pandas as pd
    >>> from prfmodel.examples import load_2d_prf_bar_stimulus
    >>> stimulus = load_2d_prf_bar_stimulus()
    >>> params = pd.DataFrame({
    ...     "mu_x": [0.0, 1.0, 0.0],
    ...     "mu_y": [1.0, 0.0, 0.0],
    ...     "sigma": [1.0, 1.5, 2.0],
    ... })
    >>> model = Gaussian2DPRFTuning()
    >>> resp = model(stimulus, params)
    >>> print(resp.shape)  # (num_units, num_y, num_x)
    (3, 128, 128)
    """

    @property
    def parameter_names(self) -> list[str]:
        """Names of parameters used by the model: `mu_y`, `mu_x`, `sigma`."""
        return ["mu_y", "mu_x", "sigma"]

    @doc
    def call(self, stimulus: PRFStimulusTensors, parameters: TensorFrame) -> Tensor:
        """
        Predict the model tuning profile for a stimulus with a 2D grid.

        Parameters
        ----------
        %(stimulus_prf_tensors)s
        %(parameters_tensors)s

        Returns
        -------
        Tensor
            Model predictions of shape `(num_units, size_y, size_x)` and dtype `dtype`.
            `num_units` is the number of rows in `parameters` and `size_y` and `size_x` are the sizes of the
            x and y stimulus grid dimension.

        """
        # Convention is y-dimension first
        return predict_gaussian_response(stimulus.grid, parameters[["mu_y", "mu_x"]], parameters[["sigma"]])


class Gaussian1DPRFTuning(BaseTuning[PRFStimulus, PRFStimulusTensors]):
    """
    One-dimensional Gaussian neuron population receptive field tuning model.

    Predicts a neuron population tuning profile to a 1D stimulus grid.
    The model has two parameters: `mu` for the location and `sigma` for the width of the Gaussian.

    Notes
    -----
    This model predicts a proper Gaussian density that is normalized by its volume (so that it integrates to one).
    This differs from other Gaussian pRF model implementations. See :doc:`Important details </important_details>`.

    Examples
    --------
    Predict a tuning profile for a 1D log numerosity stimulus grid.

    >>> import pandas as pd
    >>> from prfmodel.examples import load_1d_prf_lognumerosity_stimulus
    >>> stimulus = load_1d_prf_lognumerosity_stimulus()
    >>> params = pd.DataFrame({
    ...     "mu": [0.0, 1.0, 0.0],
    ...     "sigma": [1.0, 1.5, 2.0],
    ... })
    >>> model = Gaussian1DPRFTuning()
    >>> resp = model(stimulus, params)
    >>> print(resp.shape)  # (num_units, num_coordinates)
    (3, 8)
    """

    @property
    def parameter_names(self) -> list[str]:
        """Names of parameters used by the model: `mu` and `sigma`."""
        return ["mu", "sigma"]

    @doc
    def call(self, stimulus: PRFStimulusTensors, parameters: TensorFrame) -> Tensor:
        """
        Predict the model tuning profile for a stimulus with a 1D grid.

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
        return predict_gaussian_response(stimulus.grid, parameters[["mu"]], parameters[["sigma"]])


@doc
class Gaussian2DPRFModel(CanonicalPRFModel):
    """
    Two-dimensional isotropic Gaussian population receptive field (pRF) model.

    This class combines a 2D isotropic Gaussian pRF, impulse, scaling, and regressors model response.

    Parameters
    ----------
    %(model_encoding_prf)s
    %(model_impulse)s
    %(model_scaling)s
    %(model_regressors)s

    Notes
    -----
    %(gaussian_norm_note)s

    The canonical model follows the following steps [1]_:

    1. The 2D Gaussian pRF tuning model makes a prediction for the stimulus grid.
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
       * - ``mu_x``
         - pRF
         - x-coordinate of the Gaussian center.
       * - ``mu_y``
         - pRF
         - y-coordinate of the Gaussian center.
       * - ``sigma``
         - pRF
         - Standard deviation of the isotropic Gaussian.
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
    .. [1] Dumoulin, S. O., & Wandell, B. A. (2008). Population receptive field estimates in human visual cortex.
        *NeuroImage*, 39(2), 647-660. https://doi.org/10.1016/j.neuroimage.2007.09.034

    Examples
    --------
    Predict a model response for a 2D bar stimulus.

    >>> import pandas as pd
    >>> from prfmodel.examples import load_2d_prf_bar_stimulus
    >>> stimulus = load_2d_prf_bar_stimulus()
    >>> model = Gaussian2DPRFModel()
    >>> # Define all model parameters for 3 units
    >>> params = pd.DataFrame({
    ...     # Gaussian parameters
    ...     "mu_x": [0.0, 1.0, 0.0],
    ...     "mu_y": [1.0, 0.0, 0.0],
    ...     "sigma": [1.0, 1.5, 2.0],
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
        encoding_model: BaseStimulusEncoder | type[BaseStimulusEncoder] = PRFStimulusEncoder,
        impulse_model: BaseImpulse | type[BaseImpulse] | None = DerivativeTwoGammaImpulse,
        scaling_model: BaseScaling | type[BaseScaling] | None = BaselineAmplitude,
        regressors_model: BaseRegressors | list[BaseRegressors] | None = None,
    ):
        super().__init__(
            prf_model=Gaussian2DPRFTuning(),
            encoding_model=encoding_model,
            impulse_model=impulse_model,
            scaling_model=scaling_model,
            regressors_model=regressors_model,
        )


class PolarGaussian2DPRFTuning(BaseTuning[PRFStimulus, PRFStimulusTensors]):
    r"""Two-dimensional isotropic Gaussian pRF tuning model with its center in polar coordinates.

    Predicts the same tuning profile as :class:`Gaussian2DPRFTuning`, but the center of the Gaussian is described by its
    eccentricity `ecc`, the distance from the point (0, 0) of the stimulus coordinates, and its polar angle `angle`
    instead of `mu_x` and `mu_y`. The model has three parameters: `ecc`, `angle`, and `sigma`.

    Notes
    -----
    The center coordinates are ``mu_x = ecc * cos(angle)`` and ``mu_y = ecc * sin(angle)``. The angle is in radians
    and runs counterclockwise from the positive x-axis, like :func:`prfmodel.utils.calculate_polar_angle`.

    The model is meant for a grid search with values from :func:`prfmodel.fitters.grid_values_2d_prf_polar`. For
    least squares and stochastic gradient descent, convert the estimates to `mu_x` and `mu_y` and use
    :class:`Gaussian2DPRFTuning` instead, because the angle wraps around at :math:`\pm\pi` and the gradient of the
    angle vanishes when `ecc` is zero.

    This model predicts a proper Gaussian density that is normalized by its volume (so that it integrates to one).
    This differs from other Gaussian pRF model implementations. See :doc:`Important details </important_details>`.

    Examples
    --------
    The polar model makes the same prediction as the cartesian model for the same center.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from prfmodel.examples import load_2d_prf_bar_stimulus
    >>> stimulus = load_2d_prf_bar_stimulus()
    >>> polar = pd.DataFrame({"ecc": [1.0, 2.0], "angle": [0.0, np.pi / 2], "sigma": [1.0, 1.5]})
    >>> cartesian = pd.DataFrame({"mu_x": [1.0, 0.0], "mu_y": [0.0, 2.0], "sigma": [1.0, 1.5]})
    >>> resp_polar = PolarGaussian2DPRFTuning()(stimulus, polar)
    >>> resp_cartesian = Gaussian2DPRFTuning()(stimulus, cartesian)
    >>> print(resp_polar.shape)  # (num_units, num_y, num_x)
    (2, 128, 128)
    >>> bool(np.allclose(resp_polar, resp_cartesian, rtol=1e-4, atol=1e-5))
    True

    """

    @property
    def parameter_names(self) -> list[str]:
        """Names of parameters used by the model: `ecc`, `angle`, `sigma`."""
        return ["ecc", "angle", "sigma"]

    @doc
    def call(self, stimulus: PRFStimulusTensors, parameters: TensorFrame) -> Tensor:
        """
        Predict the model tuning profile for a stimulus with a 2D grid.

        Parameters
        ----------
        %(stimulus_prf_tensors)s
        %(parameters_tensors)s

        Returns
        -------
        Tensor
            Model predictions of shape `(num_units, size_y, size_x)` and dtype `dtype`.
            `num_units` is the number of rows in `parameters` and `size_y` and `size_x` are the sizes of the
            y and x stimulus grid dimension.

        """
        ecc = parameters["ecc"]
        angle = parameters["angle"]
        # Convention is y-dimension first: mu[:, 0] is paired with grid[..., 0] (y), mu[:, 1] with grid[..., 1] (x)
        mu = ops.stack([ecc * ops.sin(angle), ecc * ops.cos(angle)], axis=1)
        return predict_gaussian_response(stimulus.grid, mu, parameters[["sigma"]])

@doc
class PolarGaussian2DPRFModel(CanonicalPRFModel):
    r"""
    Two-dimensional isotropic Gaussian population receptive field (pRF) model with its center in polar coordinates.

    This class combines a 2D isotropic Gaussian pRF with its center described by eccentricity and polar angle
    (:class:`PolarGaussian2DPRFTuning`), impulse, scaling, and regressors model response. It makes the same predictions
    as :class:`Gaussian2DPRFModel` for the same center.

    Parameters
    ----------
    %(model_encoding_prf)s
    %(model_impulse)s
    %(model_scaling)s
    %(model_regressors)s

    Notes
    -----
    %(gaussian_norm_note)s

    The model is meant for a grid search with values from :func:`~prfmodel.fitters.grid_values_2d_prf_polar`, which
    places the pRF centers on rings around the point (0, 0). Afterwards, convert the estimates with
    :func:`init_gaussian_from_polar` and continue with :class:`Gaussian2DPRFModel` for least squares and stochastic
    gradient descent, because the angle wraps around at :math:`\pm\pi` and the gradient of the angle vanishes when
    `ecc` is zero.

    Using the default impulse and scaling models, the following columns are expected in the
    :class:`pandas.DataFrame` passed as the ``parameters`` argument to :meth:`__call__`:

    .. list-table::
       :header-rows: 1
       :widths: 20 12 53

       * - Parameter
         - Model
         - Description
       * - ``ecc``
         - pRF
         - Eccentricity of the Gaussian center (distance from (0, 0)).
       * - ``angle``
         - pRF
         - Polar angle of the Gaussian center (in radians, counterclockwise from the positive x-axis).
       * - ``sigma``
         - pRF
         - Standard deviation of the isotropic Gaussian.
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
    The polar model predicts the same response as the cartesian model for the same center.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from prfmodel.examples import load_2d_prf_bar_stimulus
    >>> stimulus = load_2d_prf_bar_stimulus()
    >>> shared = {"sigma": [1.0, 1.5], "weight_deriv": [0.5, 0.5], "baseline": [0.0, 0.1], "amplitude": [1.0, -1.0]}
    >>> polar = pd.DataFrame({"ecc": [1.0, 2.0], "angle": [0.0, np.pi / 2]} | shared)
    >>> cartesian = pd.DataFrame({"mu_x": [1.0, 0.0], "mu_y": [0.0, 2.0]} | shared)
    >>> resp_polar = PolarGaussian2DPRFModel()(stimulus, polar)
    >>> resp_cartesian = Gaussian2DPRFModel()(stimulus, cartesian)
    >>> print(resp_polar.shape)  # (num_units, num_frames)
    (2, 170)
    >>> bool(np.allclose(resp_polar, resp_cartesian, rtol=1e-4, atol=1e-5))
    True

    """

    def __init__(
        self,
        encoding_model: BaseStimulusEncoder | type[BaseStimulusEncoder] = PRFStimulusEncoder,
        impulse_model: BaseImpulse | type[BaseImpulse] | None = DerivativeTwoGammaImpulse,
        scaling_model: BaseScaling | type[BaseScaling] | None = BaselineAmplitude,
        regressors_model: BaseRegressors | list[BaseRegressors] | None = None,
    ):
        super().__init__(
            prf_model=PolarGaussian2DPRFTuning(),
            encoding_model=encoding_model,
            impulse_model=impulse_model,
            scaling_model=scaling_model,
            regressors_model=regressors_model,
        )


def init_gaussian_from_polar(polar_params: pd.DataFrame) -> pd.DataFrame:
    """
    Initialize Gaussian model parameters from fitted polar Gaussian model parameters.

    Converts the output of a fitted :class:`~prfmodel.models.prf.PolarGaussian2DPRFModel`, typically from a grid search
    with values from :func:`~prfmodel.fitters.grid_values_2d_prf_polar`, into starting parameters for a
    :class:`~prfmodel.models.prf.Gaussian2DPRFModel`, suitable for subsequent least squares and SGD.

    Parameters
    ----------
    polar_params : pandas.DataFrame
        DataFrame of fitted parameters from a :class:`~prfmodel.models.prf.PolarGaussian2DPRFModel`. Must contain the
        columns ``ecc`` and ``angle`` (plus all shared columns).

    Returns
    -------
    pandas.DataFrame
        DataFrame of Gaussian initial parameters with the columns ``mu_x`` (``= ecc * cos(angle)``) and ``mu_y``
        (``= ecc * sin(angle)``) instead of ``ecc`` and ``angle``, plus all shared columns unchanged. Rows with NaN
        parameters (e.g., units excluded from the grid search) stay NaN.

    See Also
    --------
    prfmodel.utils.calculate_eccentricity : Eccentricity of two-dimensional pRF centers (the inverse for ``ecc``).
    prfmodel.utils.calculate_polar_angle : Polar angle of two-dimensional pRF centers (the inverse for ``angle``).

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> polar_params = pd.DataFrame({
    ...     "ecc": [1.0, 2.0],
    ...     "angle": [0.0, np.pi / 2],
    ...     "sigma": [0.5, 1.0],
    ...     "baseline": [0.0, 0.1],
    ...     "amplitude": [1.0, -1.0],
    ... })
    >>> gaussian_params = init_gaussian_from_polar(polar_params)
    >>> print(list(gaussian_params.columns))
    ['sigma', 'baseline', 'amplitude', 'mu_x', 'mu_y']
    >>> print(np.round(gaussian_params[["mu_x", "mu_y"]].to_numpy(), 6).tolist())
    [[1.0, 0.0], [0.0, 2.0]]

    """
    gaussian_params = polar_params.copy()
    gaussian_params["mu_x"] = polar_params["ecc"] * np.cos(polar_params["angle"])
    gaussian_params["mu_y"] = polar_params["ecc"] * np.sin(polar_params["angle"])
    return gaussian_params.drop(columns=["ecc", "angle"])





@doc
class Gaussian1DPRFModel(CanonicalPRFModel):
    """
    One-dimensional Gaussian population receptive field (pRF) model.

    This class combines a 1D Gaussian pRF, impulse, scaling, and regressors model response.

    Parameters
    ----------
    %(model_encoding_prf)s
    %(model_impulse)s
    %(model_scaling)s
    %(model_regressors)s

    Notes
    -----
    %(gaussian_norm_note)s

    The canonical model follows the following steps [1]_:

    1. The 1D Gaussian pRF tuning model makes a prediction for the stimulus grid.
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
         - Center of the Gaussian.
       * - ``sigma``
         - pRF
         - Standard deviation of the Gaussian.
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
    .. [1] Harvey, B. M., Klein, B. P., Petridou, N., & Dumoulin, S. O. (2013). Topographic representation of
        numerosity in the human parietal cortex. *Science*, 341(6150), 1123-1126. https://doi.org/10.1126/science.1239052


    Examples
    --------
    Predict a model response for a 1D log numerosity stimulus.

    >>> import pandas as pd
    >>> from prfmodel.examples import load_1d_prf_lognumerosity_stimulus
    >>> stimulus = load_1d_prf_lognumerosity_stimulus()
    >>> model = Gaussian1DPRFModel()
    >>> # Define all model parameters for 3 units
    >>> params = pd.DataFrame({
    ...     # Gaussian parameters
    ...     "mu": [0.0, 1.0, 0.0],
    ...     "sigma": [1.0, 1.5, 2.0],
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
        encoding_model: BaseStimulusEncoder | type[BaseStimulusEncoder] = PRFStimulusEncoder,
        impulse_model: BaseImpulse | type[BaseImpulse] | None = DerivativeTwoGammaImpulse,
        scaling_model: BaseScaling | type[BaseScaling] | None = BaselineAmplitude,
        regressors_model: BaseRegressors | list[BaseRegressors] | None = None,
    ):
        super().__init__(
            prf_model=Gaussian1DPRFTuning(),
            encoding_model=encoding_model,
            impulse_model=impulse_model,
            scaling_model=scaling_model,
            regressors_model=regressors_model,
        )
