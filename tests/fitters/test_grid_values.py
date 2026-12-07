"""Tests for grid search values derived from the stimulus."""

import warnings
import numpy as np
import pytest
from keras import ops
from prfmodel.fitters import GridAlignmentWarning
from prfmodel.fitters import grid_values_1d_prf
from prfmodel.fitters import grid_values_2d_prf
from prfmodel.fitters import grid_values_prf_points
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
