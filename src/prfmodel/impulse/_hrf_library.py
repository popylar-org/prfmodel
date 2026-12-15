"""Library of canonical hemodynamic impulse responses."""

from functools import cache
from importlib.resources import files
import numpy as np
import pandas as pd
from keras import ops
from prfmodel._docstring import doc
from prfmodel.typing import Tensor
from prfmodel.utils import TensorFrame
from prfmodel.utils import get_dtype
from prfmodel.utils import normalize_response
from .base import BaseImpulse

HRF_LIBRARY_RESOLUTION = 0.1
"""Time resolution (in seconds) at which the HRFs in the GLMsingle library are sampled."""

HRF_LIBRARY_SIZE = 20
"""Number of HRFs in the GLMsingle library."""


@cache
def _load_hrf_library() -> np.ndarray:
    """Load the GLMsingle HRF library with shape `(num_hrfs, num_samples)`, sampled every 0.1 s from 0 to 50 s."""
    with files("prfmodel.data.hrf").joinpath("getcanonicalhrflibrary.tsv").open("r") as stream:
        library = np.loadtxt(stream, delimiter="\t", dtype=np.float64).T

    # Read-only, because the cached array is shared by every model instance
    library.setflags(write=False)

    return library


def _catmull_rom_weights(u: Tensor) -> Tensor:
    """Weights of the four neighbouring knots of a uniform Catmull-Rom spline.

    A Catmull-Rom spline joins neighbouring knots with one cubic polynomial per segment. Each cubic is fixed by four
    conditions: its value at both ends of the segment (the two knots) and its slope at both ends. The slope at a knot
    is the central difference of its two neighbours, `(right - left) / 2`. Both cubics that meet at a knot therefore
    share the same slope, so the spline has no corners. Written out, the value at position `u` in the segment from
    knot `k` to knot `k + 1` is a weighted sum of the four knots `k - 1`, `k`, `k + 1`, and `k + 2`, with weights
    that are polynomials in `u` and do not depend on the knot values. This function returns these weights.

    For example, `u = 0.3` gives the weights `(-0.074, 0.816, 0.290, -0.032)`: mostly knot `k`, some of knot
    `k + 1`, and small corrections from the outer knots that keep the curve smooth.

    Parameters
    ----------
    u : Tensor
        Position within the spline segment with shape `(num_units,)`, from 0 (at the left knot of the segment) to 1
        (at its right knot).

    Returns
    -------
    Tensor
        Weights with shape `(num_units, 4)` for the knots left of, at the start of, at the end of, and right of the
        segment. The weights sum to one and equal `(0, 1, 0, 0)` at `u = 0` and `(0, 0, 1, 0)` at `u = 1`.

    """
    u2 = u * u
    u3 = u2 * u

    return ops.stack(
        [
            (-u3 + 2.0 * u2 - u) / 2.0,
            (3.0 * u3 - 5.0 * u2 + 2.0) / 2.0,
            (-3.0 * u3 + 4.0 * u2 + u) / 2.0,
            (u3 - u2) / 2.0,
        ],
        axis=1,
    )


@doc
class HRFLibraryImpulse(BaseImpulse):
    """
    Impulse model that selects or interpolates a hemodynamic response function (HRF) from a library of canonical HRFs.

    The library contains 20 canonical HRFs from GLMsingle [1]_ that span the range of HRF shapes observed in the
    Natural Scenes Dataset [2]_, ordered from early to late time-to-peak. The model has a single parameter:
    `hrf_shape` is a continuous position in the library (from 0 to 19). Whole numbers select an HRF from the
    library, values in between interpolate between neighbouring HRFs.

    Parameters
    ----------
    duration : float, default=50.0
        The duration of the impulse response (in seconds). The default covers the full library, whose slowest HRFs
        have not fully returned to zero after 32 seconds.
    %(impulse_offset)s
    %(impulse_resolution)s
    %(impulse_norm)s
    %(impulse_default_parameters)s

    Notes
    -----
    Parameter `hrf_shape` must be between 0 and 19. Because neighbouring HRFs in the library are similar, it acts as
    a continuous dial from fast to slow HRFs. Between whole numbers, the response is interpolated along the library
    with a uniform Catmull-Rom spline [3]_:

    - `hrf_shape` `s` lies in the segment from HRF `k = floor(s)` to HRF `k + 1`, at position `u = s - k`. For
      example, `s = 7.3` lies 30% of the way from HRF 7 to HRF 8.
    - The response is a weighted sum of the four HRFs around this segment, `k - 1`, `k`, `k + 1`, and `k + 2`.
      For `s = 7.3`, this is `-0.074 * HRF_6 + 0.816 * HRF_7 + 0.290 * HRF_8 - 0.032 * HRF_9`.
    - The weights depend only on `u`, so the same weights apply to every time frame. In other words, the spline
      interpolates between HRFs, never along time.

    At whole numbers, the weights select a single HRF, so the interpolation reproduces the library exactly. The
    spline passes through the library HRFs smoothly (its derivative with respect to `hrf_shape` is continuous),
    which makes `hrf_shape` estimable with stochastic gradient descent.

    The first and the last segment lack one of their four HRFs: HRF -1 and HRF 20 do not exist. The model invents
    them by continuing the trend at both ends of the library for one more step, `HRF_-1 = 2 * HRF_0 - HRF_1` and
    `HRF_20 = 2 * HRF_19 - HRF_18`. They only shape the response between 0 and 1 and between 18 and 19, and never
    contribute at whole numbers.

    A typical workflow first finds the best fitting library HRF for each unit with a grid search, by adding
    `"hrf_shape": np.arange(20)` to the parameter values of a :class:`~prfmodel.fitters.GridFitter`, and then
    refines `hrf_shape` together with the other parameters with a :class:`~prfmodel.fitters.SGDFitter`.

    During this refinement, `hrf_shape` should be constrained to the library. Stochastic gradient descent knows
    nothing about the valid range of a parameter, so a step can move `hrf_shape` below 0 or above 19. There, the model
    clips `hrf_shape` to the nearest end of the library, so the gradient is zero and the estimate gets stuck at an
    invalid value. A :class:`~prfmodel.fitters.adapter.ParameterConstraint` with `lower=0.0` and `upper=19.0` in the
    adapter of the :class:`~prfmodel.fitters.SGDFitter` prevents this: the optimizer works on an unbounded scale, and
    every value on that scale maps to a position strictly inside the library. Grid search estimates at the ends of
    the library (0 or 19) lie on a bound, so also set `margin` (e.g., 0.001) to move them slightly inside. See the
    example below.

    The library is sampled every 0.1 seconds from 0 to 50 seconds. The model resamples it at its time frames by
    linear interpolation. The response is zero at frames outside of this range.

    The library is distributed with GLMsingle under the BSD 3-Clause License, Copyright (c) 2021, Kendrick Kay. See
    :doc:`Copyright </copyright>`.

    References
    ----------
    .. [1] Prince, J. S., Charest, I., Kurzawski, J. W., Pyles, J. A., Tarr, M. J., & Kay, K. N. (2022). Improving
        the accuracy of single-trial fMRI response estimates using GLMsingle. *eLife*, 11, e77599.
        https://doi.org/10.7554/eLife.77599
    .. [2] Allen, E. J., St-Yves, G., Wu, Y., Breedlove, J. L., Prince, J. S., Dowdle, L. T., ... & Kay, K. N.
        (2022). A massive 7T fMRI dataset to bridge cognitive neuroscience and artificial intelligence. *Nature
        Neuroscience*, 25(1), 116-126. https://doi.org/10.1038/s41593-021-00962-x
    .. [3] Catmull, E., & Rom, R. (1974). A class of local interpolating splines. In R. E. Barnhill & R. F.
        Riesenfeld (Eds.), *Computer Aided Geometric Design* (pp. 317-326). Academic Press.

    Examples
    --------
    Predict the impulse responses of the first and last HRF in the library.

    >>> import pandas as pd
    >>> impulse_model = HRFLibraryImpulse()
    >>> params = pd.DataFrame({"hrf_shape": [0, 19]})
    >>> resp = impulse_model(params)
    >>> print(resp.shape)  # (num_units, num_frames)
    (2, 50)

    Find the best fitting HRF for each unit with a grid search.

    >>> import numpy as np
    >>> from prfmodel.examples import load_2d_prf_bar_stimulus
    >>> from prfmodel.fitters import GridFitter
    >>> from prfmodel.models.prf import Gaussian2DPRFModel
    >>> stimulus = load_2d_prf_bar_stimulus()
    >>> model = Gaussian2DPRFModel(impulse_model=HRFLibraryImpulse(), scaling_model=None)
    >>> fitter = GridFitter(model=model, stimulus=stimulus)
    >>> data = np.random.default_rng(0).standard_normal((1, stimulus.design.shape[0]))
    >>> param_values = {"mu_y": [0.0], "mu_x": [0.0], "sigma": [1.0], "hrf_shape": np.arange(20)}
    >>> history, params_grid = fitter.fit(data, param_values)
    >>> print(list(params_grid.columns))
    ['mu_y', 'mu_x', 'sigma', 'hrf_shape']

    Keep `hrf_shape` inside the library when refining the grid search estimates with stochastic gradient descent.

    >>> from prfmodel.fitters import SGDFitter
    >>> from prfmodel.fitters.adapter import Adapter, ParameterConstraint
    >>> hrf_shape_constraint = ParameterConstraint(["hrf_shape"], lower=0.0, upper=19.0, margin=0.001)
    >>> sgd_fitter = SGDFitter(model=model, stimulus=stimulus, adapter=Adapter([hrf_shape_constraint]))

    """

    def __init__(
        self,
        duration: float = 50.0,
        offset: float = 0.0,
        resolution: float | None = None,
        norm: str | None = "sum",
        default_parameters: dict[str, float] | None = None,
    ):
        super().__init__(duration, offset, resolution, norm, default_parameters)

        # Keyed by dtype and resolution rather than by dtype alone: 'at_resolution' makes shallow copies that
        # would otherwise share this cache and read a library resampled at another resolution.
        self._library: dict[tuple[str, float], np.ndarray] = {}

    @property
    def parameter_names(self) -> list[str]:
        """Parameter names are: `hrf_shape`."""
        return ["hrf_shape"]

    @doc
    def check_parameter_values(self, parameters: pd.DataFrame) -> None:
        """Check that the parameter values lie inside the domain the model is defined on.

        If not already present, adds default parameter columns to ``parameters``.

        Parameters
        ----------
        %(parameters)s

        Raises
        ------
        ValueError
            When `hrf_shape` is not between 0 and 19.

        """
        parameters = self._join_default_parameters(parameters)

        if "hrf_shape" in parameters.columns:
            hrf_shape = parameters["hrf_shape"].to_numpy()

            if ((hrf_shape < 0) | (hrf_shape > HRF_LIBRARY_SIZE - 1)).any():
                msg = f"Parameter 'hrf_shape' must be between 0 and {HRF_LIBRARY_SIZE - 1}"
                raise ValueError(msg)

        super().check_parameter_values(parameters)

    @doc
    def get_library(self, dtype: str | None = None) -> Tensor:
        """
        Get the HRF library resampled at the time frames of the model.

        Parameters
        ----------
        %(dtype)s

        Returns
        -------
        :data:`prfmodel.typing.Tensor`
            The unnormalized HRF library with shape `(20, num_frames)`.

        """
        dtype = get_dtype(dtype)
        key = (dtype, self._sampling_resolution)

        if key not in self._library:
            library = _load_hrf_library()
            library_times = np.arange(library.shape[1]) * HRF_LIBRARY_RESOLUTION
            # Built in float64 rather than from 'get_frames', so that the interpolation does not depend on dtype
            times = np.arange(self.num_frames) * self._sampling_resolution + self.offset
            resampled = np.stack([np.interp(times, library_times, hrf, left=0.0, right=0.0) for hrf in library])
            self._library[key] = resampled.astype(dtype)

        return ops.convert_to_tensor(self._library[key], dtype=dtype)

    @doc
    def call(self, parameters: TensorFrame) -> Tensor:
        """
        Predict the impulse response.

        Parameters
        ----------
        %(parameters_tensors)s :attr:`default_parameters` must already be merged in.

        Returns
        -------
        :data:`prfmodel.typing.Tensor`
            The predicted impulse response with shape `(num_units, num_frames)`.

        """
        parameters = self._join_default_parameters(parameters)
        library = self.get_library(parameters.dtype)

        # The response is a Catmull-Rom spline along the library (see the class notes). The comments below follow
        # three example units with 'hrf_shape' 7.3, 0.25, and 19.0.

        # 1. Padding. The segment from HRF k to HRF k + 1 needs the four HRFs k - 1, k, k + 1, and k + 2. The first
        #    segment (0 to 1) would need HRF -1 and the last segment (18 to 19) would need HRF 20, which do not
        #    exist. Invent them by continuing the trend at each end for one more step: HRF -1 = 2 * HRF 0 - HRF 1
        #    and HRF 20 = 2 * HRF 19 - HRF 18. This makes the slope at both ends point at the only real neighbour.
        #    The invented HRFs get zero weight at whole numbers, so they never replace a library HRF.
        #    'padded' has 22 rows: HRF -1, HRF 0 to 19, HRF 20. HRF k is therefore row k + 1 of 'padded'.
        padded = ops.concatenate(
            [2.0 * library[:1] - library[1:2], library, 2.0 * library[-1:] - library[-2:-1]],
            axis=0,
        )  # (22, num_frames)

        # 2. One value per unit. Clipped so that the model stays defined when an optimizer briefly steps outside of
        #    the library (e.g., to 19.2); 'check_parameter_values' already rejects such values from the user.
        hrf_shape = ops.clip(ops.reshape(parameters[["hrf_shape"]], (-1,)), 0.0, HRF_LIBRARY_SIZE - 1.0)

        # 3. Split into the segment and the position 'u' within it:
        #        hrf_shape  7.3   0.25   19.0
        #        floor      7     0      19
        #        segment    7     0      18     <- there are 19 segments (0 to 18), so 19.0 is the end of segment 18
        #        u          0.3   0.25   1.0
        #    The segment only changes in jumps and has no useful gradient, so it is treated as a constant. The
        #    gradient with respect to 'hrf_shape' flows through 'u' and the weights (step 5).
        segment = ops.stop_gradient(ops.clip(ops.floor(hrf_shape), 0.0, HRF_LIBRARY_SIZE - 2.0))
        u = hrf_shape - segment  # (num_units,)

        # 4. Gather the four HRFs around each segment. Because HRF k is row k + 1 of 'padded', the padded rows
        #    'segment + [0, 1, 2, 3]' are HRFs 'segment - 1' to 'segment + 2':
        #        segment 7  -> padded rows  7,  8,  9, 10 -> HRFs  6,  7,  8,  9
        #        segment 0  -> padded rows  0,  1,  2,  3 -> HRFs -1,  0,  1,  2
        #        segment 18 -> padded rows 18, 19, 20, 21 -> HRFs 17, 18, 19, 20
        #    Gathered with 'ops.take' so that this also works when 'hrf_shape' is a tensor in a compiled function.
        rows = ops.expand_dims(ops.cast(segment, "int32"), 1) + ops.expand_dims(ops.arange(4, dtype="int32"), 0)
        neighbours = ops.take(padded, rows, axis=0)  # (num_units, 4, num_frames)

        # 5. Blend the four HRFs with the spline weights, which depend only on 'u':
        #        u 0.3  -> (-0.074, 0.816, 0.290, -0.032)
        #        u 0.25 -> (-0.070, 0.867, 0.227, -0.023)
        #        u 1.0  -> ( 0,     0,     1,      0    )  <- exactly HRF 19
        #    The weights get a trailing axis, so each weight scales every time frame of its HRF. Summing over the
        #    four HRFs gives one response per unit.
        weights = _catmull_rom_weights(u)  # (num_units, 4)
        response = ops.sum(ops.expand_dims(weights, 2) * neighbours, axis=1)  # (num_units, num_frames)

        return normalize_response(response, self.norm)
