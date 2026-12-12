"""Parameter values for grid search derived from the stimulus."""

import warnings
from collections.abc import Sequence
import numpy as np
from keras import ops
from prfmodel._docstring import doc
from prfmodel.stimuli import PRFStimulus
from prfmodel.typing import Tensor

_MAX_ALIGNMENT_SEARCH = 1000

# Names of the pRF center parameters of the Gaussian pRF models, for each number of stimulus dimensions. The order is
# the order of the columns of the points: x before y.
_DEFAULT_CENTER_NAMES = {1: ("mu",), 2: ("mu_x", "mu_y")}

# Default radius of the smallest ring of polar points, in stimulus grid spacings. It does not depend on the number of
# rings, so that more rings always make the points denser, including near the origin.
_SMALLEST_ECCENTRICITY_SPACINGS = 2.0


class GridAlignmentWarning(UserWarning):
    """Warning for when the edges or the midpoint of a stimulus do not fall on grid values.

    For polar points, the warning is raised when the midpoint of the stimulus is not at (0, 0), the center of the
    rings, or when a given number of angles does not include all meridians.
    """


def _is_aligned(values: np.ndarray, targets: tuple[float, ...]) -> bool:
    """Check whether all targets coincide with one of the values (up to floating point error)."""
    tolerance = 1e-6 * (values[-1] - values[0]) / max(len(values) - 1, 1)
    return all(np.any(np.isclose(values, target, rtol=0.0, atol=tolerance)) for target in targets)


def _mu_values(coordinates: np.ndarray, num_mu: int, mu_extent: float, name: str) -> np.ndarray:
    """Compute grid values for a pRF center coordinate and warn if they are not aligned with the stimulus."""
    if num_mu < 1:
        msg = f"'num_mu' must be at least 1, but is {num_mu}"
        raise ValueError(msg)

    if mu_extent <= 0.0:
        msg = f"'mu_extent' must be positive, but is {mu_extent}"
        raise ValueError(msg)

    stim_min, stim_max = float(np.min(coordinates)), float(np.max(coordinates))
    midpoint = (stim_min + stim_max) / 2.0
    half_range = mu_extent * (stim_max - stim_min) / 2.0

    def make_values(num: int) -> np.ndarray:
        return np.linspace(midpoint - half_range, midpoint + half_range, num)

    values = make_values(num_mu)
    targets = (stim_min, midpoint, stim_max)

    if not _is_aligned(values, targets):
        candidates = range(num_mu + 1, num_mu + _MAX_ALIGNMENT_SEARCH)
        suggestion = next((num for num in candidates if _is_aligned(make_values(num), targets)), None)
        msg = f"The edges or the midpoint of the stimulus do not fall on the grid values of '{name}'"
        if suggestion is not None:
            msg += f"; use 'num_mu={suggestion}' to align them"
        warnings.warn(msg, category=GridAlignmentWarning, stacklevel=3)

    return values


def _resolution(coordinates: list[np.ndarray]) -> float:
    """Return the smallest spacing between the stimulus coordinates across all dimensions."""
    steps = [np.diff(np.unique(coords)) for coords in coordinates]
    return float(min(np.min(step) for step in steps if step.size > 0))


def _extent(coordinates: list[np.ndarray]) -> float:
    """Return the largest range of the stimulus coordinates across all dimensions."""
    return float(max(np.ptp(coords) for coords in coordinates))


def _sigma_values(
    coordinates: list[np.ndarray],
    num_sigma: int,
    sigma_range: tuple[float, float] | None,
    log_sigma: bool,
) -> np.ndarray:
    """Compute grid values for the pRF size."""
    if sigma_range is None:
        # From the resolution of the stimulus to its full extent
        sigma_min = _resolution(coordinates)
        sigma_max = _extent(coordinates)
    else:
        sigma_min, sigma_max = sigma_range

    if log_sigma:
        if sigma_min <= 0.0:
            msg = f"The lower limit of 'sigma_range' must be positive when 'log_sigma=True', but is {sigma_min}"
            raise ValueError(msg)
        return np.geomspace(sigma_min, sigma_max, num_sigma)

    return np.linspace(sigma_min, sigma_max, num_sigma)


def _check_dimensions(stimulus: PRFStimulus, expected: int) -> None:
    num_dim = stimulus.grid.shape[-1]

    if num_dim != expected:
        msg = f"Stimulus must be {expected}-dimensional, but has {num_dim} dimensions"
        raise ValueError(msg)


@doc
def grid_values_2d_prf(  # noqa: PLR0913
    stimulus: PRFStimulus,
    num_mu: int = 21,
    mu_extent: float = 2.0,
    num_sigma: int = 20,
    sigma_range: tuple[float, float] | None = None,
    log_sigma: bool = True,
) -> dict[str, np.ndarray]:
    """Create grid search values for the center and size of a two-dimensional population receptive field (pRF).

    The values for the pRF center coordinates `mu_x` and `mu_y` span the stimulus, extended beyond it by `mu_extent`
    around its midpoint. The values for the pRF size `sigma` range from the resolution to the extent of the stimulus
    by default.

    Parameters
    ----------
    %(stimulus_prf)s
    num_mu : int, optional
        Number of values for each of `mu_x` and `mu_y`.
    mu_extent : float, optional
        Range of the pRF center values relative to the range of the stimulus. With `1.0`, the values span exactly the
        stimulus; with `2.0` (the default), they span twice its range around its midpoint.
    num_sigma : int, optional
        Number of values for `sigma`.
    sigma_range : tuple[float, float] or None, optional
        Smallest and largest value for `sigma`. If `None`, the smallest value is the spacing of the stimulus grid and
        the largest value is the largest extent of the stimulus (in `x` or `y`).
    log_sigma : bool, optional
        Whether the values for `sigma` are log-spaced (the default) or linearly spaced.

    Returns
    -------
    dict[str, numpy.ndarray]
        Values for `mu_x`, `mu_y`, and `sigma` that can be passed to :meth:`prfmodel.fitters.GridFitter.fit`.
        Values for the other model parameters (e.g., `baseline` and `amplitude`) must be added, for example, with
        the `|` operator.

    Raises
    ------
    ValueError
        If the stimulus is not 2-dimensional, `num_mu` is smaller than one, `mu_extent` is not positive, or the lower
        limit of `sigma_range` is not positive when `log_sigma=True`.

    Warns
    -----
    GridAlignmentWarning
        If the edges or the midpoint of the stimulus do not fall on the values for `mu_x` or `mu_y`. Aligned values
        make it possible to tell exactly whether an estimated pRF center lies inside the stimulus. The warning
        suggests a value for `num_mu` that aligns them.

    See Also
    --------
    grid_values_2d_prf_polar : Grid search values for two-dimensional pRFs with centers on rings around the origin.
    grid_values_prf_points : Grid search values for a pRF with its center at given points.
    polar_points : pRF centers on rings around the origin of a two-dimensional stimulus.
    grid_values_1d_prf : Grid search values for one-dimensional pRFs.

    Examples
    --------
    >>> import numpy as np
    >>> from prfmodel.examples import load_2d_prf_bar_stimulus
    >>> stimulus = load_2d_prf_bar_stimulus()  # Spans about -4 to 4 degrees in x and y
    >>> values = grid_values_2d_prf(stimulus, num_mu=9, num_sigma=5)
    >>> np.round(values["mu_x"], 2)
    array([-8.01, -6.01, -4.01, -2.  ,  0.  ,  2.  ,  4.01,  6.01,  8.01])
    >>> np.round(values["sigma"], 2)
    array([0.06, 0.21, 0.71, 2.39, 8.01])
    >>> parameter_values = values | {"baseline": [0.0], "amplitude": [1.0]}

    """
    _check_dimensions(stimulus, 2)

    # The grid stores y in grid[..., 0] (varying along rows) and x in grid[..., 1] (varying along columns)
    y_coordinates = stimulus.grid[:, 0, 0]
    x_coordinates = stimulus.grid[0, :, 1]

    return {
        "mu_x": _mu_values(x_coordinates, num_mu, mu_extent, "mu_x"),
        "mu_y": _mu_values(y_coordinates, num_mu, mu_extent, "mu_y"),
        "sigma": _sigma_values([x_coordinates, y_coordinates], num_sigma, sigma_range, log_sigma),
    }


def grid_values_1d_prf(  # noqa: PLR0913
    stimulus: PRFStimulus,
    num_mu: int = 49,
    mu_extent: float = 2.0,
    num_sigma: int = 50,
    sigma_range: tuple[float, float] | None = None,
    log_sigma: bool = True,
) -> dict[str, np.ndarray]:
    """Create grid search values for the center and size of a one-dimensional pRF from the stimulus.

    The values for the pRF center `mu` span the stimulus coordinates, extended beyond them by `mu_extent` around their
    midpoint. The values for the pRF size `sigma` range from the smallest spacing to the full range of the stimulus
    coordinates by default.

    Parameters
    ----------
    stimulus : PRFStimulus
        One-dimensional stimulus. The coordinates do not need to be regularly spaced.
    num_mu : int, optional
        Number of values for `mu`.
    mu_extent : float, optional
        Range of the pRF center values relative to the range of the stimulus coordinates. With `1.0`, the values span
        exactly the stimulus; with `2.0` (the default), they span twice its range around its midpoint.
    num_sigma : int, optional
        Number of values for `sigma`.
    sigma_range : tuple[float, float] or None, optional
        Smallest and largest value for `sigma`. If `None`, the smallest value is the smallest spacing between the
        stimulus coordinates and the largest value is their range.
    log_sigma : bool, optional
        Whether the values for `sigma` are log-spaced (the default) or linearly spaced. Log spacing samples small pRFs,
        whose predictions change quickly with their size, more densely.

    Returns
    -------
    dict[str, numpy.ndarray]
        Values for `mu` and `sigma` that can be passed to :meth:`prfmodel.fitters.GridFitter.fit`. Values for the
        other model parameters (e.g., `baseline` and `amplitude`) must be added, for example, with the `|` operator.

    Raises
    ------
    ValueError
        If the stimulus is not 1-dimensional, `num_mu` is smaller than one, `mu_extent` is not positive, or the lower
        limit of `sigma_range` is not positive when `log_sigma=True`.

    Warns
    -----
    GridAlignmentWarning
        If the edges or the midpoint of the stimulus do not fall on the values for `mu`. The warning suggests a value
        for `num_mu` that aligns them.

    See Also
    --------
    grid_values_2d_prf : Grid search values for two-dimensional pRFs.

    Examples
    --------
    >>> import numpy as np
    >>> from prfmodel.examples import load_1d_prf_lognumerosity_stimulus
    >>> stimulus = load_1d_prf_lognumerosity_stimulus()  # Log numerosities from log(1) to log(20)
    >>> values = grid_values_1d_prf(stimulus, num_mu=9, num_sigma=5)
    >>> np.round(values["mu"], 2)
    array([-1.5 , -0.75,  0.  ,  0.75,  1.5 ,  2.25,  3.  ,  3.74,  4.49])
    >>> np.round(values["sigma"], 2)
    array([0.15, 0.32, 0.68, 1.43, 3.  ])

    """
    _check_dimensions(stimulus, 1)

    coordinates = stimulus.grid[..., 0]

    return {
        "mu": _mu_values(coordinates, num_mu, mu_extent, "mu"),
        "sigma": _sigma_values([coordinates], num_sigma, sigma_range, log_sigma),
    }


def grid_values_prf_points(  # noqa: PLR0913
    stimulus: PRFStimulus,
    points: Tensor | np.ndarray | Sequence,
    names: Sequence[str] | None = None,
    num_sigma: int = 20,
    sigma_range: tuple[float, float] | None = None,
    log_sigma: bool = True,
) -> dict[str | tuple[str, ...], np.ndarray]:
    """Create grid search values for a pRF with its center at given points.

    Instead of a regular grid of center values, the grid search tries the pRF center at each of the given points,
    with every value of the pRF size `sigma`. The points can be anywhere, for example, denser near the fixation point
    or only where pRFs are expected. Works for stimuli with any number of dimensions.

    Parameters
    ----------
    stimulus : PRFStimulus
        Stimulus whose coordinates set the default values of `sigma` and the number of dimensions of the points.
    points : Tensor, numpy.ndarray, or sequence
        pRF centers of shape `(num_points, num_dim)`, one row per point and one column per stimulus dimension, in the
        order of `names`. For the default names, the columns are `x` before `y` for a 2D stimulus. For a 1D stimulus,
        the points can also have shape `(num_points,)`.
    names : sequence of str or None, optional
        Names of the pRF center parameters, one per column of `points`. If `None` (the default), the names of the
        Gaussian pRF models are used: `("mu",)` for a 1D stimulus and `("mu_x", "mu_y")` for a 2D stimulus. Must be
        given for stimuli with other numbers of dimensions.
    num_sigma : int, optional
        Number of values for `sigma`.
    sigma_range : tuple[float, float] or None, optional
        Smallest and largest value for `sigma`. If `None`, the smallest value is the smallest spacing of the stimulus
        coordinates and the largest value is their largest range across the dimensions.
    log_sigma : bool, optional
        Whether the values for `sigma` are log-spaced (the default) or linearly spaced. Log spacing samples small pRFs,
        whose predictions change quickly with their size, more densely.

    Returns
    -------
    dict
        Values that can be passed to :meth:`prfmodel.fitters.GridFitter.fit`: the points under a tuple key of the
        names (e.g., ``("mu_x", "mu_y")``), so that their coordinates vary together, and the values for `sigma`
        under the key ``"sigma"``. Values for the other model parameters (e.g., `baseline` and `amplitude`) must be
        added, for example, with the `|` operator.

    Raises
    ------
    ValueError
        If `points` does not have one column per stimulus dimension, is empty, or contains NaN or infinite values;
        if `names` is not given for a stimulus with no default names or does not have one name per dimension; or if
        the lower limit of `sigma_range` is not positive when `log_sigma=True`.

    See Also
    --------
    polar_points : pRF centers on rings around the origin of a two-dimensional stimulus.
    grid_values_2d_prf_polar : Shortcut for `polar_points` followed by this function.
    grid_values_2d_prf : Grid search values for two-dimensional pRFs on a regular grid.
    grid_values_1d_prf : Grid search values for one-dimensional pRFs on a regular grid.

    Examples
    --------
    >>> import numpy as np
    >>> from prfmodel.examples import load_2d_prf_bar_stimulus
    >>> stimulus = load_2d_prf_bar_stimulus()  # Spans about -4 to 4 degrees in x and y
    >>> points = [[0.0, 0.0], [1.0, 2.0], [-3.0, 0.5]]  # (x, y) of each pRF center
    >>> values = grid_values_prf_points(stimulus, points, num_sigma=5)
    >>> list(values)
    [('mu_x', 'mu_y'), 'sigma']
    >>> values[("mu_x", "mu_y")].shape
    (3, 2)
    >>> np.round(values["sigma"], 2)
    array([0.06, 0.21, 0.71, 2.39, 8.01])
    >>> parameter_values = values | {"baseline": [0.0], "amplitude": [1.0]}

    """
    num_dim = stimulus.grid.shape[-1]

    # A copy, so that changing the points afterwards does not change the returned values
    points = np.array(ops.convert_to_numpy(points), dtype=float)

    if points.ndim == 1 and num_dim == 1:
        points = points[:, np.newaxis]

    if points.ndim != 2 or points.shape[1] != num_dim:  # noqa: PLR2004 (2D array)
        msg = (
            f"'points' must have shape (num_points, {num_dim}) for a {num_dim}-dimensional stimulus, "
            f"but has shape {points.shape}"
        )
        raise ValueError(msg)

    if len(points) == 0:
        msg = "'points' must contain at least one point"
        raise ValueError(msg)

    if not np.all(np.isfinite(points)):
        msg = "'points' must not contain NaN or infinite values"
        raise ValueError(msg)

    if names is None:
        if num_dim not in _DEFAULT_CENTER_NAMES:
            msg = f"There are no default parameter names for a {num_dim}-dimensional stimulus; pass 'names'"
            raise ValueError(msg)
        names = _DEFAULT_CENTER_NAMES[num_dim]

    names = tuple(names)

    if len(names) != num_dim:
        msg = f"'names' must have one name per stimulus dimension ({num_dim}), but has {len(names)}: {names}"
        raise ValueError(msg)

    # The coordinates of each dimension, wherever they vary in the grid
    coordinates = [np.unique(stimulus.grid[..., dim]) for dim in range(num_dim)]

    return {
        names: points,
        "sigma": _sigma_values(coordinates, num_sigma, sigma_range, log_sigma),
    }


def polar_points(
    stimulus: PRFStimulus,
    num_eccentricity: int = 16,
    mu_extent: float = 2.0,
    eccentricity_range: tuple[float, float] | None = None,
    num_polar_angle: int | None = None,
) -> np.ndarray:
    r"""Create pRF centers on rings around the origin of a two-dimensional stimulus.

    The points lie on rings around the point (0, 0) of the stimulus coordinates, which must be the midpoint of the
    stimulus (normally the fixation point). The radii of the rings (the eccentricities) are log-spaced, so that the
    rings are dense near the origin, where pRFs tend to be small, and sparse in the periphery, where they tend to be
    large. Each ring has the same number of points, evenly spaced around the full circle. Pass the points to
    :func:`grid_values_prf_points` to create values for :meth:`prfmodel.fitters.GridFitter.fit`, or use
    :func:`grid_values_2d_prf_polar` to do both in one call.

    Parameters
    ----------
    stimulus : PRFStimulus
        Two-dimensional stimulus whose coordinates set the default radii of the rings.
    num_eccentricity : int, optional
        Number of rings. Must be at least two.
    mu_extent : float, optional
        Radius of the outer ring relative to half the largest extent of the stimulus (in `x` or `y`). With `1.0`, the
        outer ring reaches the edges of the stimulus along its wider axis; with `2.0` (the default), it reaches as far
        as the default center values of :func:`grid_values_2d_prf` along that axis. Ignored if `eccentricity_range` is
        given.
    eccentricity_range : tuple[float, float] or None, optional
        Radii of the smallest and the largest ring. If `None`, the largest radius is set by `mu_extent` and the
        smallest radius is two stimulus grid spacings (see Notes).
    num_polar_angle : int or None, optional
        Number of points on each ring. If `None`, it is chosen so that the grid cells are roughly square, that is,
        the distance between neighboring points on a ring is about the same as the distance between neighboring
        rings. It is rounded to a multiple of four, so that there are points on the horizontal and vertical
        meridians. A given value is used as is, with a warning if it is not a multiple of four.

    Returns
    -------
    numpy.ndarray
        Points of shape `(num_eccentricity * num_polar_angle, 2)` with the columns `x` and `y`, ring by ring from the
        smallest to the largest. On each ring, the points start at the polar angle :math:`-\pi` (the negative x-axis)
        and run counterclockwise, like :func:`prfmodel.utils.calculate_polar_angle`.

    Raises
    ------
    ValueError
        If the stimulus is not 2-dimensional, `num_eccentricity` is smaller than two, `mu_extent` is not positive,
        `num_polar_angle` is smaller than one, or the smallest radius is not positive or not smaller than the largest.

    Warns
    -----
    GridAlignmentWarning
        If the midpoint of the stimulus is not at (0, 0) (by more than half the spacing of the stimulus grid),
        because the rings are centered on (0, 0). Also if a given `num_polar_angle` is not a multiple of four, so that
        not all meridians have points. The warning suggests a value for `num_polar_angle` that aligns them.

    See Also
    --------
    grid_values_2d_prf_polar : Shortcut for `polar_points` followed by `grid_values_prf_points`.
    grid_values_prf_points : Grid search values for a pRF with its center at given points.
    grid_values_2d_prf : Grid search values for two-dimensional pRFs on a regular grid.
    prfmodel.utils.calculate_eccentricity : Eccentricity of two-dimensional pRF centers.
    prfmodel.utils.calculate_polar_angle : Polar angle of two-dimensional pRF centers.

    Notes
    -----
    With log-spaced rings, the distance between two neighboring rings at eccentricity :math:`r` is about
    :math:`r \ln q`, where :math:`q` is the ratio between neighboring eccentricities. The distance between
    neighboring points on a ring is :math:`2 \pi r / n`, where :math:`n` is the number of angles. Both grow in
    proportion to :math:`r`, so the grid cells keep their shape across eccentricities, and they are square for
    :math:`n = 2 \pi / \ln q`. The default for `num_polar_angle` is this value rounded to a multiple of four.

    By default, the smallest ring has a radius of two stimulus grid spacings, whatever the number of rings. pRFs
    closer to the origin than the smallest ring still have candidates on it, at most two grid spacings away. Because
    the smallest ring does not move with `num_eccentricity`, more rings always make the points denser, also near the
    origin. With many rings, neighboring points near the origin can be closer together than the stimulus can resolve,
    so some of their predictions are nearly identical; this costs candidates but not accuracy.
    The outer edge of the points is a circle, so with `mu_extent=1.0` the corners of a rectangular stimulus are not
    covered.

    Examples
    --------
    >>> import numpy as np
    >>> from prfmodel.examples import load_2d_prf_bar_stimulus
    >>> stimulus = load_2d_prf_bar_stimulus()  # Spans about -4 to 4 degrees in x and y
    >>> points = polar_points(stimulus, num_eccentricity=5, mu_extent=1.0)
    >>> points.shape  # 5 rings with 8 points each, chosen for roughly square grid cells
    (40, 2)
    >>> np.unique(np.round(np.hypot(points[:, 0], points[:, 1]), 1))  # Radii of the rings
    array([0.1, 0.3, 0.7, 1.7, 4. ])
    >>> values = grid_values_prf_points(stimulus, points)
    >>> parameter_values = values | {"baseline": [0.0], "amplitude": [1.0]}

    """
    return _polar_points(stimulus, num_eccentricity, mu_extent, eccentricity_range, num_polar_angle)


def _polar_points(
    stimulus: PRFStimulus,
    num_eccentricity: int,
    mu_extent: float,
    eccentricity_range: tuple[float, float] | None,
    num_polar_angle: int | None,
) -> np.ndarray:
    """Create the points for `polar_points`.

    Must be called directly from a public function, so that warnings (with `stacklevel=3`) point to the user's code.
    """
    _check_dimensions(stimulus, 2)

    # Log spacing needs at least two rings to define the ratio between them
    if num_eccentricity < 2:  # noqa: PLR2004
        msg = f"'num_eccentricity' must be at least 2, but is {num_eccentricity}"
        raise ValueError(msg)

    if mu_extent <= 0.0:
        msg = f"'mu_extent' must be positive, but is {mu_extent}"
        raise ValueError(msg)

    if num_polar_angle is not None and num_polar_angle < 1:
        msg = f"'num_polar_angle' must be at least 1, but is {num_polar_angle}"
        raise ValueError(msg)

    # The grid stores y in grid[..., 0] (varying along rows) and x in grid[..., 1] (varying along columns)
    y_coordinates = stimulus.grid[:, 0, 0]
    x_coordinates = stimulus.grid[0, :, 1]
    coordinates = [x_coordinates, y_coordinates]

    resolution = _resolution(coordinates)
    half_extent = _extent(coordinates) / 2.0

    # The rings are centered on the point (0, 0) of the stimulus coordinates, from which eccentricity and polar angle
    # are measured. The midpoint of the stimulus (normally the fixation point) must be at (0, 0).
    midpoint_x, midpoint_y = ((float(np.min(coords)) + float(np.max(coords))) / 2.0 for coords in coordinates)
    if np.hypot(midpoint_x, midpoint_y) > resolution / 2.0:
        msg = (
            f"The midpoint of the stimulus (x={midpoint_x:.3g}, y={midpoint_y:.3g}) is not at (0, 0), "
            "where the rings of the polar points are centered"
        )
        warnings.warn(msg, category=GridAlignmentWarning, stacklevel=3)

    if eccentricity_range is None:
        eccentricity_max = mu_extent * half_extent
        eccentricity_min = _SMALLEST_ECCENTRICITY_SPACINGS * resolution
    else:
        eccentricity_min, eccentricity_max = eccentricity_range

    if not 0.0 < eccentricity_min < eccentricity_max:
        msg = (
            "The smallest eccentricity must be positive and smaller than the largest, "
            f"but they are {eccentricity_min} and {eccentricity_max}"
        )
        raise ValueError(msg)

    eccentricity = np.geomspace(eccentricity_min, eccentricity_max, num_eccentricity)

    if num_polar_angle is None:
        # Square grid cells: the spacing on a ring (2 pi r / n) equals the spacing between rings (r ln q).
        # Rounded to a multiple of four, so that the angles include 0, pi/2, pi, and -pi/2 (the meridians)
        num_polar_angle = 4 * max(1, int(np.round(2.0 * np.pi / np.log(eccentricity[1] / eccentricity[0]) / 4.0)))
    elif num_polar_angle % 4 != 0:
        suggestion = 4 * max(1, round(num_polar_angle / 4))
        msg = f"Not all meridians have points; use 'num_polar_angle={suggestion}' to align them"
        if num_polar_angle % 2 != 0:
            msg += " (an odd number also makes the points asymmetric left and right)"
        warnings.warn(msg, category=GridAlignmentWarning, stacklevel=3)

    angle = np.linspace(-np.pi, np.pi, num_polar_angle, endpoint=False)

    # cos(pi / 2) is about 6e-17 rather than 0 in floating point. Set such values to exactly 0, so that the points on
    # the meridians lie exactly on the axes.
    cos_angle, sin_angle = np.cos(angle), np.sin(angle)
    cos_angle[np.isclose(cos_angle, 0.0, rtol=0.0, atol=1e-12)] = 0.0
    sin_angle[np.isclose(sin_angle, 0.0, rtol=0.0, atol=1e-12)] = 0.0

    # Ring by ring: the outer product gives one row per ring and one column per angle
    x = np.outer(eccentricity, cos_angle).ravel()
    y = np.outer(eccentricity, sin_angle).ravel()

    return np.stack([x, y], axis=1)


@doc
def grid_values_2d_prf_polar(  # noqa: PLR0913
    stimulus: PRFStimulus,
    num_eccentricity: int = 16,
    mu_extent: float = 2.0,
    eccentricity_range: tuple[float, float] | None = None,
    num_polar_angle: int | None = None,
    num_sigma: int = 20,
    sigma_range: tuple[float, float] | None = None,
    log_sigma: bool = True,
) -> dict[str | tuple[str, ...], np.ndarray]:
    """Create grid search values for a two-dimensional pRF with its center on rings around the origin.

    A shortcut for :func:`polar_points` followed by :func:`grid_values_prf_points`: the pRF centers lie on log-spaced
    rings around the point (0, 0) of the stimulus, dense near it and sparse in the periphery, and each center is tried
    with every value of the pRF size `sigma`. Use the two functions separately to modify the points before the grid
    search.

    Parameters
    ----------
    %(stimulus_prf)s
    num_eccentricity : int, optional
        Number of rings. Must be at least two.
    mu_extent : float, optional
        Radius of the outer ring relative to half the largest extent of the stimulus (in `x` or `y`). Ignored if
        `eccentricity_range` is given. See :func:`polar_points`.
    eccentricity_range : tuple[float, float] or None, optional
        Radii of the smallest and the largest ring. If `None`, the largest radius is set by `mu_extent` and the
        smallest radius is two stimulus grid spacings.
    num_polar_angle : int or None, optional
        Number of points on each ring. If `None`, it is chosen so that the grid cells are roughly square, rounded to a
        multiple of four. See :func:`polar_points`.
    num_sigma : int, optional
        Number of values for `sigma`.
    sigma_range : tuple[float, float] or None, optional
        Smallest and largest value for `sigma`. If `None`, the smallest value is the spacing of the stimulus grid and
        the largest value is the largest extent of the stimulus (in `x` or `y`).
    log_sigma : bool, optional
        Whether the values for `sigma` are log-spaced (the default) or linearly spaced.

    Returns
    -------
    dict
        Values that can be passed to :meth:`prfmodel.fitters.GridFitter.fit`: the pRF centers under the key
        ``("mu_x", "mu_y")``, so that their coordinates vary together, and the values for `sigma` under the key
        ``"sigma"``. Values for the other model parameters (e.g., `baseline` and `amplitude`) must be added, for
        example, with the `|` operator.

    Raises
    ------
    ValueError
        If the stimulus is not 2-dimensional, `num_eccentricity` is smaller than two, `mu_extent` is not positive,
        `num_polar_angle` is smaller than one, the smallest radius is not positive or not smaller than the largest, or
        the lower limit of `sigma_range` is not positive when `log_sigma=True`.

    Warns
    -----
    GridAlignmentWarning
        If the midpoint of the stimulus is not at (0, 0), or a given `num_polar_angle` is not a multiple of four.

    See Also
    --------
    polar_points : pRF centers on rings around the origin of a two-dimensional stimulus.
    grid_values_prf_points : Grid search values for a pRF with its center at given points.
    grid_values_2d_prf : Grid search values for two-dimensional pRFs on a regular grid.

    Examples
    --------
    >>> import numpy as np
    >>> from prfmodel.examples import load_2d_prf_bar_stimulus
    >>> stimulus = load_2d_prf_bar_stimulus()  # Spans about -4 to 4 degrees in x and y
    >>> values = grid_values_2d_prf_polar(stimulus, num_eccentricity=5, mu_extent=1.0, num_sigma=5)
    >>> list(values)
    [('mu_x', 'mu_y'), 'sigma']
    >>> values[("mu_x", "mu_y")].shape  # 5 rings with 8 points each
    (40, 2)
    >>> parameter_values = values | {"baseline": [0.0], "amplitude": [1.0]}

    """
    points = _polar_points(stimulus, num_eccentricity, mu_extent, eccentricity_range, num_polar_angle)
    return grid_values_prf_points(
        stimulus,
        points,
        num_sigma=num_sigma,
        sigma_range=sigma_range,
        log_sigma=log_sigma,
    )
