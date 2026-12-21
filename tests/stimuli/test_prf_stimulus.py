"""Test PRFStimulus class."""

import numpy as np
import pytest

# Needs to be imported to recreate stimulus from repr
from numpy import array  # noqa: F401
from prfmodel.exceptions import ShapeError
from prfmodel.exceptions import ShapeMismatchError
from prfmodel.stimuli import PRFStimulus


def test_grid_design_shape_error():
    """Test that shape mismatches are detected correctly by PRFStimulus."""
    with pytest.raises(ShapeMismatchError):
        _ = PRFStimulus(
            design=np.zeros((1, 2)),
            grid=np.zeros((1, 1)),
            frame_duration=1.0,
        )


def test_grid_dimension_error():
    """Test that grid axis-count vs last-dim mismatches are detected correctly by PRFStimulus."""
    with pytest.raises(ShapeError):
        _ = PRFStimulus(
            design=np.zeros((1, 1, 2)),
            grid=np.zeros((1, 2, 1)),
            frame_duration=1.0,
        )


def test_dimension_labels_error():
    """Test that label-count vs grid-dim mismatches are detected correctly by PRFStimulus."""
    with pytest.raises(ValueError, match="dimension_labels"):
        _ = PRFStimulus(
            design=np.zeros((1, 2)),
            grid=np.zeros((2, 1)),
            dimension_labels=["y", "x"],
            frame_duration=1.0,
        )


@pytest.fixture
def stimulus():
    """Stimulus object."""
    return PRFStimulus(
        design=np.zeros((1, 2, 1)),
        grid=np.zeros((2, 1, 2)),
        dimension_labels=["y", "x"],
        frame_duration=1.0,
    )


@pytest.fixture
def stimulus_1d():
    """Stimulus object."""
    return PRFStimulus(
        design=np.zeros((1, 2)),
        grid=np.zeros((2, 1)),
        dimension_labels=["x"],
        frame_duration=1.0,
    )


def test_repr(stimulus: PRFStimulus):
    """Test machine-readable string representation of PRFStimulus."""
    stimulus_2 = eval(repr(stimulus))  # noqa: S307

    assert stimulus == stimulus_2


def test_str(stimulus: PRFStimulus):
    """Test human-readable string representation of PRFStimulus."""
    assert str(stimulus) == (
        "PRFStimulus(design=array[1, 2, 1], grid=array[2, 1, 2], frame_duration=1.0, dimension_labels=['y', 'x'])"
    )


def test_eq(stimulus: PRFStimulus):
    """Test equality of two PRFStimulus objects."""
    stimulus_2 = PRFStimulus(
        design=np.zeros((1, 2, 1)),
        grid=np.zeros((2, 1, 2)),
        dimension_labels=["y", "x"],
        frame_duration=1.0,
    )

    assert stimulus == stimulus_2


def test_ne(stimulus: PRFStimulus):
    """Test inequality of two PRFStimulus objects."""
    stimulus_3 = PRFStimulus(
        design=np.zeros((1, 2, 2)),
        grid=np.zeros((2, 2, 2)),
        dimension_labels=["y", "x"],
        frame_duration=1.0,
    )

    assert stimulus != stimulus_3


def test_ne_different_type(stimulus: PRFStimulus):
    """Test inequality of PRFStimulus object and object with different type."""
    assert stimulus != np.zeros((3, 3, 3))


def test_hash_error(stimulus: PRFStimulus):
    """Test that hashing raises an error."""
    with pytest.raises(TypeError):
        hash(stimulus)


@pytest.mark.parametrize(
    ("dimensions", "axis"),
    [("1D", "width"), ("2D", "width"), ("2D", "height"), ("3D", "depth")],
)
def test_rectangular_grid(dimensions: str, axis: str):
    """Check that rectangular grids can be created."""
    width = 10
    height = 20
    depth = 10

    scale = 2

    match axis:
        case "width":
            width *= scale
        case "height":
            height *= scale
        case "depth":
            depth *= scale

    num_frames = 10

    # 1D shape
    design_shape: tuple[int, ...] = (num_frames, width)
    grid_shape: tuple[int, ...] = (width, 1)

    match dimensions:
        case "2D":
            design_shape = (num_frames, height, width)
            grid_shape = (height, width, 2)
        case "3D":
            design_shape = (num_frames, height, width, depth)
            grid_shape = (height, width, depth, 3)

    design = np.zeros(design_shape)
    grid = np.zeros(grid_shape)

    stimulus = PRFStimulus(
        design=design,
        grid=grid,
        frame_duration=1.0,
    )

    assert isinstance(stimulus, PRFStimulus)


@pytest.mark.parametrize("direction", ["horizontal", "vertical"])
def test_create_2d_bar_stimulus(direction: str):
    """Check that a valid 2D bar stimulus can be created."""
    stimulus = PRFStimulus.create_2d_bar_stimulus(
        num_frames=10,
        width=5,
        height=4,
        direction=direction,
        frame_duration=1.0,
    )

    assert isinstance(stimulus, PRFStimulus)
    # First and last frame should be empty
    assert np.all(stimulus.design[0] == 0.0)
    assert np.all(stimulus.design[-1] == 0.0)

    # Design should have range 0-1
    assert np.min(stimulus.design) == 0.0
    assert np.max(stimulus.design) == 1.0

    match direction:
        case "horizontal":
            # For horizontal bars, each row (height axis) should have the same value within a frame
            # Each row in the frame should be constant
            rows_equal = np.all(stimulus.design == stimulus.design[:, [0], :])  # (10,5,4) == (10,1,4)
            assert np.all(rows_equal)
        case "vertical":
            # For vertical bars, each column (width axis) should have the same value within a frame
            # All values in each column should be equal for all frames
            cols_equal = np.all(stimulus.design == stimulus.design[:, :, [0]])
            assert np.all(cols_equal)


def test_frame_duration_is_required():
    """Test that a stimulus cannot be created without a frame duration.

    Without one, impulse models would fall back to a fixed sampling interval that is silently wrong for any other
    repetition time.

    """
    with pytest.raises(TypeError, match="frame_duration"):
        PRFStimulus(design=np.zeros((1, 2, 1)), grid=np.zeros((2, 1, 2)))  # type: ignore[call-arg]


@pytest.mark.parametrize("frame_duration", [0.0, -0.9])
def test_frame_duration_must_be_positive(frame_duration: float):
    """Test that a non-positive frame duration is rejected."""
    with pytest.raises(ValueError, match="'frame_duration' must be > 0"):
        PRFStimulus(design=np.zeros((1, 2, 1)), grid=np.zeros((2, 1, 2)), frame_duration=frame_duration)


def test_ne_frame_duration(stimulus: PRFStimulus):
    """Test that stimuli that only differ in their frame duration are not equal."""
    stimulus_2 = PRFStimulus(
        design=stimulus.design,
        grid=stimulus.grid,
        frame_duration=2.0,
        dimension_labels=stimulus.dimension_labels,
    )

    assert stimulus != stimulus_2


def test_to_tensors_keeps_frame_duration_as_float(stimulus: PRFStimulus):
    """Test that the frame duration stays a Python float so that it is a constant when traced."""
    tensors = stimulus.to_tensors()

    assert type(tensors.frame_duration) is float
    assert tensors.frame_duration == stimulus.frame_duration


def test_create_2d_bar_stimulus_frame_duration():
    """Test that the bar stimulus factory forwards the frame duration."""
    frame_duration = 0.9
    stimulus = PRFStimulus.create_2d_bar_stimulus(num_frames=10, width=5, height=4, frame_duration=frame_duration)

    assert stimulus.frame_duration == frame_duration
