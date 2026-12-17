"""Tests for grid search values derived from the stimulus."""

import warnings
from collections.abc import Callable
from typing import Any
import numpy as np
import pytest
from keras import ops
from prfmodel.fitters import GridAlignmentWarning
from prfmodel.fitters import grid_values_1d_prf
from prfmodel.fitters import grid_values_2d_prf
from prfmodel.fitters import grid_values_2d_prf_polar
from prfmodel.fitters import grid_values_prf_points
from prfmodel.fitters import polar_points
from prfmodel.stimuli import PRFStimulus


def _stimulus_2d(x: np.ndarray, y: np.ndarray) -> PRFStimulus:
    xv, yv = np.meshgrid(x, y)
    # y is stacked first because it varies along the row axis
    grid = np.stack((yv, xv), axis=-1)
    return PRFStimulus(design=np.zeros((3, len(y), len(x))), grid=grid, frame_duration=1.0)


def _stimulus_1d(coordinates: np.ndarray) -> PRFStimulus:
    return PRFStimulus(
        design=np.eye(len(coordinates)),
        grid=ops.convert_to_numpy(coordinates)[:, np.newaxis],
        frame_duration=1.0,
    )


def _stimulus_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> PRFStimulus:
    # Coordinate i varies along grid axis i, as 'PRFStimulus' expects
    grid = np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1)
    return PRFStimulus(design=np.zeros((2, len(x), len(y), len(z))), grid=grid, frame_duration=1.0)


@pytest.fixture
def stimulus_2d() -> PRFStimulus:
    """Non-square, asymmetric 2D stimulus with x in [0, 8] and y in [-1, 1]."""
    return _stimulus_2d(np.linspace(0.0, 8.0, 17), np.linspace(-1.0, 1.0, 5))


def test_grid_values_2d_prf_keys(stimulus_2d: PRFStimulus):
    """Test that values are returned for the pRF center and size."""
    values = grid_values_2d_prf(stimulus_2d)
    assert list(values) == ["mu_x", "mu_y", "sigma"]
    assert len(values["mu_x"]) == len(values["mu_y"]) == 21  # noqa: PLR2004
    assert len(values["sigma"]) == 20  # noqa: PLR2004


@pytest.mark.parametrize(("mu_extent", "num_mu"), [(1.0, 5), (2.0, 9), (1.5, 7)])
def test_grid_values_2d_prf_extent(stimulus_2d: PRFStimulus, mu_extent: float, num_mu: int):
    """Test that the center values span the stimulus range scaled around its midpoint for each axis separately."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GridAlignmentWarning)
        values = grid_values_2d_prf(stimulus_2d, num_mu=num_mu, mu_extent=mu_extent)
    np.testing.assert_allclose(values["mu_x"][[0, -1]], [4.0 - 4.0 * mu_extent, 4.0 + 4.0 * mu_extent])
    np.testing.assert_allclose(values["mu_y"][[0, -1]], [-mu_extent, mu_extent])
    assert len(values["mu_x"]) == num_mu


def test_grid_values_2d_prf_aligned(stimulus_2d: PRFStimulus):
    """Test that the stimulus edges and midpoint fall on aligned grid values without a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", GridAlignmentWarning)
        values = grid_values_2d_prf(stimulus_2d, num_mu=21, mu_extent=2.0)
    for target in (0.0, 4.0, 8.0):
        assert np.any(np.isclose(values["mu_x"], target))
    for target in (-1.0, 0.0, 1.0):
        assert np.any(np.isclose(values["mu_y"], target))


def test_grid_values_2d_prf_reproduces_manual_grid():
    """Test that the defaults reproduce a grid extended to twice the stimulus range with 21 values."""
    stimulus = PRFStimulus.create_2d_bar_stimulus(num_frames=5, width=64, height=64, frame_duration=1.0)
    grid_min, grid_max = stimulus.grid.min(axis=(0, 1)), stimulus.grid.max(axis=(0, 1))
    values = grid_values_2d_prf(stimulus)
    np.testing.assert_allclose(values["mu_x"], np.linspace(2 * grid_min[1], 2 * grid_max[1], 21))
    np.testing.assert_allclose(values["mu_y"], np.linspace(2 * grid_min[0], 2 * grid_max[0], 21))


@pytest.mark.parametrize(("num_mu", "suggestion"), [(20, 21), (8, 9)])
def test_grid_values_2d_prf_misaligned_warning(stimulus_2d: PRFStimulus, num_mu: int, suggestion: int):
    """Test that misaligned center values raise a warning that suggests an aligned number of values."""
    with pytest.warns(GridAlignmentWarning, match=f"num_mu={suggestion}"):
        grid_values_2d_prf(stimulus_2d, num_mu=num_mu, mu_extent=2.0)


def test_grid_values_2d_prf_default_sigma(stimulus_2d: PRFStimulus):
    """Test that the default sigma values range log-spaced from the grid spacing to the largest stimulus extent."""
    sigma = grid_values_2d_prf(stimulus_2d, num_sigma=5)["sigma"]
    np.testing.assert_allclose(sigma[[0, -1]], [0.5, 8.0])
    np.testing.assert_allclose(np.diff(np.log(sigma)), np.log(16.0) / 4)


def test_grid_values_2d_prf_linear_sigma(stimulus_2d: PRFStimulus):
    """Test that sigma values can be linearly spaced with a custom range."""
    sigma = grid_values_2d_prf(stimulus_2d, num_sigma=4, sigma_range=(0.0, 3.0), log_sigma=False)["sigma"]
    np.testing.assert_allclose(sigma, [0.0, 1.0, 2.0, 3.0])


def test_grid_values_2d_prf_invalid(stimulus_2d: PRFStimulus):
    """Test that invalid arguments raise errors."""
    with pytest.raises(ValueError, match="2-dimensional"):
        grid_values_2d_prf(_stimulus_1d(np.arange(3.0)))
    with pytest.raises(ValueError, match="num_mu"):
        grid_values_2d_prf(stimulus_2d, num_mu=0)
    with pytest.raises(ValueError, match="mu_extent"):
        grid_values_2d_prf(stimulus_2d, mu_extent=0.0)
    with pytest.raises(ValueError, match="positive"):
        grid_values_2d_prf(stimulus_2d, sigma_range=(0.0, 1.0))


def test_grid_values_1d_prf():
    """Test that 1D values span irregular stimulus coordinates and sigma ranges from their smallest spacing."""
    stimulus = _stimulus_1d(np.log(np.array([1.0, 2.0, 3.0, 20.0])))
    with warnings.catch_warnings():
        warnings.simplefilter("error", GridAlignmentWarning)
        values = grid_values_1d_prf(stimulus)
    assert list(values) == ["mu", "sigma"]
    # Twice the stimulus range around its midpoint
    np.testing.assert_allclose(values["mu"][[0, -1]], [-np.log(20.0) / 2, 3 * np.log(20.0) / 2])
    assert len(values["mu"]) == 49  # noqa: PLR2004
    np.testing.assert_allclose(values["sigma"][[0, -1]], [np.log(1.5), np.log(20.0)])
    # Log-spaced
    np.testing.assert_allclose(np.diff(np.log(values["sigma"])), np.diff(np.log(values["sigma"]))[0])


def test_grid_values_1d_prf_extent():
    """Test that the 1D center values can span exactly the stimulus with linearly spaced sigma values."""
    values = grid_values_1d_prf(_stimulus_1d(np.arange(5.0)), num_mu=5, mu_extent=1.0, num_sigma=4, log_sigma=False)
    np.testing.assert_allclose(values["mu"], [0.0, 1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(values["sigma"], [1.0, 2.0, 3.0, 4.0])


def test_grid_values_1d_prf_misaligned_warning():
    """Test that misaligned 1D center values raise a warning."""
    with pytest.warns(GridAlignmentWarning, match="'mu'"):
        grid_values_1d_prf(_stimulus_1d(np.arange(5.0)), num_mu=50)


def test_grid_values_1d_prf_invalid():
    """Test that a stimulus that is not 1-dimensional raises an error."""
    with pytest.raises(ValueError, match="1-dimensional"):
        grid_values_1d_prf(_stimulus_2d(np.arange(3.0), np.arange(3.0)))


def test_grid_values_prf_points_2d(stimulus_2d: PRFStimulus):
    """Test that 2D points are returned under the center names, with the sigma values of the regular 2D grid."""
    points = [[0.0, 0.0], [1.5, -0.5], [7.0, 1.0]]
    values = grid_values_prf_points(stimulus_2d, points)

    assert list(values) == [("mu_x", "mu_y"), "sigma"]
    np.testing.assert_array_equal(values[("mu_x", "mu_y")], points)
    assert values[("mu_x", "mu_y")].dtype == np.float64
    np.testing.assert_array_equal(values["sigma"], grid_values_2d_prf(stimulus_2d)["sigma"])


def test_grid_values_prf_points_sigma_options(stimulus_2d: PRFStimulus):
    """Test that the number, range, and spacing of the sigma values can be set."""
    sigma = grid_values_prf_points(
        stimulus_2d,
        [[0.0, 0.0]],
        num_sigma=4,
        sigma_range=(0.0, 3.0),
        log_sigma=False,
    )["sigma"]
    np.testing.assert_allclose(sigma, [0.0, 1.0, 2.0, 3.0])


@pytest.mark.parametrize("points", [[0.0, 1.0, 2.5], [[0.0], [1.0], [2.5]]])
def test_grid_values_prf_points_1d(points: list):
    """Test that 1D points can be a flat list or a single column, with the sigma values of the regular 1D grid."""
    stimulus = _stimulus_1d(np.log(np.array([1.0, 2.0, 3.0, 20.0])))
    values = grid_values_prf_points(stimulus, points)

    assert list(values) == [("mu",), "sigma"]
    np.testing.assert_array_equal(values[("mu",)], [[0.0], [1.0], [2.5]])
    np.testing.assert_array_equal(values["sigma"], grid_values_1d_prf(stimulus, num_sigma=20)["sigma"])


def test_grid_values_prf_points_are_copied(stimulus_2d: PRFStimulus):
    """Test that changing the points afterwards does not change the returned values."""
    points = np.array([[0.0, 0.0], [1.0, 1.0]])
    values = grid_values_prf_points(stimulus_2d, points)
    points[0, 0] = 5.0

    np.testing.assert_array_equal(values[("mu_x", "mu_y")], [[0.0, 0.0], [1.0, 1.0]])


def test_grid_values_prf_points_custom_names(stimulus_2d: PRFStimulus):
    """Test that the names set the key, in the order of the columns of the points."""
    values = grid_values_prf_points(stimulus_2d, [[0.5, 2.0]], names=["mu_y", "mu_x"])

    assert list(values) == [("mu_y", "mu_x"), "sigma"]


def test_grid_values_prf_points_3d():
    """Test that a 3D stimulus needs names, and that sigma spans all three dimensions."""
    # Spacings 1.0, 0.5, and 1.0; ranges 4.0, 1.0, and 2.0
    stimulus = _stimulus_3d(np.linspace(0.0, 4.0, 5), np.linspace(0.0, 1.0, 3), np.linspace(0.0, 2.0, 3))
    points = [[1.0, 0.5, 1.0], [3.0, 0.0, 2.0]]

    with pytest.raises(ValueError, match="no default parameter names for a 3-dimensional stimulus; pass 'names'"):
        grid_values_prf_points(stimulus, points)

    values = grid_values_prf_points(stimulus, points, names=("mu_x", "mu_y", "mu_z"))

    np.testing.assert_array_equal(values[("mu_x", "mu_y", "mu_z")], points)
    # From the smallest spacing to the largest range across the dimensions
    np.testing.assert_allclose(values["sigma"][[0, -1]], [0.5, 4.0])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        # Three columns for a 2D stimulus
        ({"points": [[0.0, 0.0, 0.0]]}, r"must have shape \(num_points, 2\)"),
        # A flat list is only accepted for a 1D stimulus
        ({"points": [0.0, 1.0]}, r"must have shape \(num_points, 2\)"),
        ({"points": np.zeros((0, 2))}, "at least one point"),
        ({"points": [[np.nan, 0.0]]}, "NaN or infinite"),
        ({"points": [[np.inf, 0.0]]}, "NaN or infinite"),
        ({"points": [[0.0, 0.0]], "names": ["mu_x"]}, "one name per stimulus dimension"),
        ({"points": [[0.0, 0.0]], "sigma_range": (0.0, 1.0)}, "positive"),
    ],
)
def test_grid_values_prf_points_invalid(stimulus_2d: PRFStimulus, kwargs: dict, message: str):
    """Test that invalid points, names, and sigma ranges raise errors."""
    with pytest.raises(ValueError, match=message):
        grid_values_prf_points(stimulus_2d, **kwargs)


@pytest.fixture
def stimulus_centered() -> PRFStimulus:
    """Non-square 2D stimulus centered on (0, 0) with x in [-4, 4], y in [-2, 2], and a grid spacing of 0.5."""
    return _stimulus_2d(np.linspace(-4.0, 4.0, 17), np.linspace(-2.0, 2.0, 9))


def _ring_radii(points: np.ndarray, num_eccentricity: int) -> np.ndarray:
    """Return the radius of each ring, after checking that all points on a ring have the same radius."""
    radii = np.hypot(points[:, 0], points[:, 1]).reshape(num_eccentricity, -1)
    np.testing.assert_allclose(radii, radii[:, :1] * np.ones_like(radii))
    return radii[:, 0]


def test_polar_points_shape(stimulus_centered: PRFStimulus):
    """Test that the points have one row per ring and angle, and the two columns x and y."""
    points = polar_points(stimulus_centered, num_polar_angle=12)
    assert points.shape == (16 * 12, 2)
    assert points.dtype == np.float64


@pytest.mark.parametrize("num_eccentricity", [2, 5, 16, 40])
def test_polar_points_default_radii(stimulus_centered: PRFStimulus, num_eccentricity: int):
    """Test that the smallest ring is two grid spacings for any number of rings and that the rings are log-spaced."""
    eccentricity = _ring_radii(polar_points(stimulus_centered, num_eccentricity=num_eccentricity), num_eccentricity)

    # Two grid spacings of 0.5
    np.testing.assert_allclose(eccentricity[0], 1.0)
    np.testing.assert_allclose(eccentricity[-1], 8.0)
    np.testing.assert_allclose(eccentricity[1:] / eccentricity[:-1], eccentricity[1] / eccentricity[0])


def test_polar_points_order():
    """Test that the points go ring by ring, each from the angle -pi counterclockwise."""
    stimulus = _stimulus_2d(np.linspace(-4.0, 4.0, 17), np.linspace(-4.0, 4.0, 17))
    points = polar_points(stimulus, num_eccentricity=2, eccentricity_range=(1.0, 2.0), num_polar_angle=8)

    angle = np.pi * np.arange(-4, 4) / 4
    ring = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    np.testing.assert_allclose(points, np.concatenate([ring, 2.0 * ring]), atol=1e-12)


def test_polar_points_on_the_axes_are_exact(stimulus_centered: PRFStimulus):
    """Test that the points on the meridians have exactly zero as their other coordinate.

    In floating point, cos(pi / 2) is about 6e-17 rather than 0, which would put these points slightly off the axes.

    """
    num_eccentricity = 16
    points = polar_points(stimulus_centered, num_eccentricity=num_eccentricity)

    # Two points per ring on each axis
    assert np.sum(points[:, 0] == 0.0) == 2 * num_eccentricity
    assert np.sum(points[:, 1] == 0.0) == 2 * num_eccentricity


def test_polar_points_more_rings_cover_origin_better():
    """Test that more rings never move the pRF centers near the origin further away.

    The test points lie within one unit of the origin, which has no center of its own. With a fine stimulus grid
    (spacing 0.0625, like real stimuli), a smallest ring that moved outward with the number of rings would leave these
    test points further from every center as rings are added.

    """
    stimulus = _stimulus_2d(np.linspace(-4.0, 4.0, 129), np.linspace(-4.0, 4.0, 129))

    rng = np.random.default_rng(0)
    radius = np.sqrt(rng.uniform(0.0, 1.0, 2000))
    direction = rng.uniform(-np.pi, np.pi, 2000)
    targets = np.concatenate([[[0.0, 0.0]], np.stack([radius * np.cos(direction), radius * np.sin(direction)], axis=1)])

    largest_distances = []
    for num_eccentricity in [5, 8, 12, 16, 24]:
        centers = polar_points(stimulus, num_eccentricity=num_eccentricity)
        distances = np.linalg.norm(targets[:, None, :] - centers[None, :, :], axis=-1).min(axis=1)
        largest_distances.append(distances.max())

    assert np.all(np.diff(largest_distances) <= 1e-9), largest_distances  # noqa: PLR2004


@pytest.mark.parametrize("mu_extent", [1.0, 1.5])
def test_polar_points_mu_extent(stimulus_centered: PRFStimulus, mu_extent: float):
    """Test that the largest ring is half the largest stimulus extent scaled by mu_extent."""
    eccentricity = _ring_radii(polar_points(stimulus_centered, mu_extent=mu_extent), 16)
    np.testing.assert_allclose(eccentricity[-1], 4.0 * mu_extent)


def test_polar_points_eccentricity_range(stimulus_centered: PRFStimulus):
    """Test that eccentricity_range overrides the default range and mu_extent."""
    points = polar_points(stimulus_centered, num_eccentricity=4, mu_extent=1.0, eccentricity_range=(0.25, 2.0))
    np.testing.assert_allclose(_ring_radii(points, 4), [0.25, 0.5, 1.0, 2.0])


@pytest.mark.parametrize("num_eccentricity", [2, 5, 19, 40])
def test_polar_points_default_num_polar_angle(stimulus_centered: PRFStimulus, num_eccentricity: int):
    """Test that the default number of angles is a multiple of four close to the one for square grid cells."""
    points = polar_points(stimulus_centered, num_eccentricity=num_eccentricity)
    num_polar_angle = len(points) // num_eccentricity
    eccentricity = _ring_radii(points, num_eccentricity)
    square_cells = 2 * np.pi / np.log(eccentricity[1] / eccentricity[0])
    assert num_polar_angle % 4 == 0
    assert abs(num_polar_angle - square_cells) <= 2  # noqa: PLR2004


def test_polar_points_explicit_num_polar_angle(stimulus_centered: PRFStimulus):
    """Test that a given number of angles is used as is, with a warning if it is not a multiple of four."""
    with pytest.warns(GridAlignmentWarning, match="num_polar_angle=8"):
        points = polar_points(stimulus_centered, num_eccentricity=3, num_polar_angle=7)
    assert len(points) == 3 * 7


def test_polar_points_aligned_num_polar_angle_no_warning(stimulus_centered: PRFStimulus):
    """Test that a given multiple of four does not raise a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", GridAlignmentWarning)
        polar_points(stimulus_centered, num_polar_angle=12)


def test_polar_points_symmetric(stimulus_centered: PRFStimulus):
    """Test that the default points are mirror symmetric in x and y."""
    points = polar_points(stimulus_centered)

    for mirrored in (points * [-1.0, 1.0], points * [1.0, -1.0]):
        # Distance from every mirrored point to the closest original point
        dist = np.linalg.norm(mirrored[:, None, :] - points[None, :, :], axis=-1)
        np.testing.assert_allclose(dist.min(axis=1), 0.0, atol=1e-9)


def test_polar_points_off_center_warning(stimulus_2d: PRFStimulus):
    """Test that a stimulus whose midpoint is not at (0, 0) raises a warning."""
    with pytest.warns(GridAlignmentWarning, match=r"not at \(0, 0\)"):
        polar_points(stimulus_2d)


@pytest.mark.parametrize("offset", [0.0, 0.2])
def test_polar_points_centered_no_warning(offset: float):
    """Test that a midpoint within half a grid spacing (0.25) of (0, 0) does not raise a warning."""
    stimulus = _stimulus_2d(np.linspace(-4.0, 4.0, 17) + offset, np.linspace(-2.0, 2.0, 9))
    with warnings.catch_warnings():
        warnings.simplefilter("error", GridAlignmentWarning)
        polar_points(stimulus)


def test_polar_points_invalid(stimulus_centered: PRFStimulus):
    """Test that invalid arguments raise errors."""
    with pytest.raises(ValueError, match="2-dimensional"):
        polar_points(_stimulus_1d(np.arange(3.0)))
    with pytest.raises(ValueError, match="num_eccentricity"):
        polar_points(stimulus_centered, num_eccentricity=1)
    with pytest.raises(ValueError, match="mu_extent"):
        polar_points(stimulus_centered, mu_extent=0.0)
    with pytest.raises(ValueError, match="num_polar_angle"):
        polar_points(stimulus_centered, num_polar_angle=0)
    for eccentricity_range in [(0.0, 1.0), (2.0, 1.0)]:
        with pytest.raises(ValueError, match="smallest eccentricity"):
            polar_points(stimulus_centered, eccentricity_range=eccentricity_range)


def test_polar_points_extent_below_smallest_ring(stimulus_centered: PRFStimulus):
    """Test that an outer ring inside the default smallest ring (two grid spacings, 1.0) raises an error."""
    # mu_extent=0.2 puts the outer ring at 0.2 * 4.0 = 0.8
    with pytest.raises(ValueError, match="smallest eccentricity"):
        polar_points(stimulus_centered, mu_extent=0.2)


def test_grid_values_2d_prf_polar_matches_two_steps(stimulus_centered: PRFStimulus):
    """Test that the shortcut gives the same values as polar_points followed by grid_values_prf_points."""
    polar_kwargs: dict[str, Any] = {"num_eccentricity": 6, "mu_extent": 1.5, "num_polar_angle": 12}
    sigma_kwargs: dict[str, Any] = {"num_sigma": 7, "sigma_range": (0.1, 2.0), "log_sigma": False}

    values = grid_values_2d_prf_polar(stimulus_centered, **polar_kwargs, **sigma_kwargs)
    points = polar_points(stimulus_centered, **polar_kwargs)
    expected = grid_values_prf_points(stimulus_centered, points, **sigma_kwargs)

    assert list(values) == [("mu_x", "mu_y"), "sigma"]
    np.testing.assert_array_equal(values[("mu_x", "mu_y")], expected[("mu_x", "mu_y")])
    np.testing.assert_array_equal(values["sigma"], expected["sigma"])


def test_grid_values_2d_prf_polar_eccentricity_range(stimulus_centered: PRFStimulus):
    """Test that the eccentricity range is passed on to the points."""
    values = grid_values_2d_prf_polar(stimulus_centered, eccentricity_range=(0.5, 3.0))
    radii = np.hypot(values[("mu_x", "mu_y")][:, 0], values[("mu_x", "mu_y")][:, 1])
    np.testing.assert_allclose([radii.min(), radii.max()], [0.5, 3.0])


@pytest.mark.parametrize("function", [polar_points, grid_values_2d_prf_polar])
def test_polar_warnings_point_to_caller(stimulus_2d: PRFStimulus, function: Callable):
    """Test that the warnings of the polar functions point to the line that calls them, not into prfmodel."""
    with pytest.warns(GridAlignmentWarning) as record:
        function(stimulus_2d, num_polar_angle=6)
    assert len(record) == 2  # noqa: PLR2004 (off center, and num_polar_angle not a multiple of four)
    assert all(warning.filename == __file__ for warning in record)


def test_grid_values_2d_prf_polar_invalid(stimulus_centered: PRFStimulus):
    """Test that invalid arguments raise errors."""
    with pytest.raises(ValueError, match="2-dimensional"):
        grid_values_2d_prf_polar(_stimulus_1d(np.arange(3.0)))
    with pytest.raises(ValueError, match="num_eccentricity"):
        grid_values_2d_prf_polar(stimulus_centered, num_eccentricity=1)
    with pytest.raises(ValueError, match="sigma_range"):
        grid_values_2d_prf_polar(stimulus_centered, sigma_range=(0.0, 1.0))
