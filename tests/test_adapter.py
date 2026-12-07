"""Tests for adapter and transformations."""

from collections.abc import Callable
import numpy as np
import pandas as pd
import pytest
from keras import ops
from prfmodel.fitters.adapter import Adapter
from prfmodel.fitters.adapter import HRFShapeConstraint
from prfmodel.fitters.adapter import ParameterConstraint
from prfmodel.fitters.adapter import ParameterTransform
from prfmodel.utils import TensorFrame

parameterize_params_wrapper = pytest.mark.parametrize("params_wrapper", [pd.DataFrame, TensorFrame])


@pytest.fixture
def params(num_rows: int = 10):
    """Parameters dictionary."""
    return {
        "x": np.linspace(-5, 5, num_rows),
        "y": np.linspace(0, 5, num_rows),
        "z": np.linspace(1, 5, num_rows),
    }


@pytest.fixture
def transform(request: pytest.FixtureRequest):
    """Transform object."""
    return ParameterTransform(
        request.param[0],
        request.param[1],
        request.param[2],
    )


@pytest.mark.float64
@parameterize_params_wrapper
@pytest.mark.parametrize("transform", [(["x"], ops.log, ops.exp), (["y", "z"], ops.sqrt, ops.square)], indirect=True)
def test_parameter_transform(transform: ParameterTransform, params_wrapper: type, params: dict):
    """Test that transformation and inverse give the correct results."""
    params = params_wrapper(params)

    result_transformed = transform.transform(params)
    result_inverse = transform.inverse(params)

    for param in transform.parameter_names:
        ref_transformed = ops.convert_to_numpy(transform.transform_fun(params[param]))
        result_transformed_param = ops.convert_to_numpy(result_transformed[param])
        np.testing.assert_allclose(
            result_transformed_param,
            ref_transformed,
            equal_nan=True,
            err_msg="Transform does not give correct results",
        )

        ref_inverse = ops.convert_to_numpy(transform.inverse_fun(params[param]))
        result_inverse_param = ops.convert_to_numpy(result_inverse[param])
        np.testing.assert_allclose(
            result_inverse_param[np.isfinite(result_inverse_param)],
            ref_inverse[np.isfinite(ref_inverse)],
            equal_nan=True,
            err_msg="Inverse transform does not give correct results",
        )


@pytest.mark.float64
@parameterize_params_wrapper
def test_parameter_transform_inverse(params_wrapper: type, params: dict):
    """Test that transform(inverse(input)) == input for valid transform ranges."""
    params = params_wrapper(params)
    transform = ParameterTransform(["z"], ops.log, ops.exp)
    result_transformed = transform.transform(params)
    result_inverse = transform.inverse(result_transformed)

    np.testing.assert_allclose(ops.convert_to_numpy(result_inverse["z"]), ops.convert_to_numpy(params["z"]))


@pytest.mark.parametrize(("transform_fun", "inverse_fun"), [(ops.log, ops.exp), (np.log, np.exp)])
def test_parameter_transform_dataframe_holds_host_values(
    transform_fun: Callable,
    inverse_fun: Callable,
    params: dict,
):
    """Test that transforming a dataframe stores NumPy values, whichever kind of function is used.

    A `keras.ops` function returns a backend tensor, which can live on an accelerator (e.g., CUDA or Apple MPS)
    that pandas cannot read directly. The transformed dataframe must hold host values either way, and the columns
    that are not transformed must be left as they are. The float64 columns are transformed in float32, as
    `SGDFitter` requests by default, which also works on accelerators without float64 support (e.g., Apple MPS).

    """
    params = pd.DataFrame(params)
    transform = ParameterTransform(["z"], transform_fun, inverse_fun)

    result_transformed = transform.transform(params, dtype="float32")
    result_inverse = transform.inverse(result_transformed, dtype="float32")

    for result in (result_transformed, result_inverse):
        assert isinstance(result, pd.DataFrame)
        assert isinstance(result["z"].to_numpy(), np.ndarray)
        pd.testing.assert_frame_equal(result[["x", "y"]], params[["x", "y"]])

    np.testing.assert_allclose(result_transformed["z"].to_numpy(), np.log(params["z"].to_numpy()), rtol=1e-6)
    np.testing.assert_allclose(result_inverse["z"].to_numpy(), params["z"].to_numpy(), rtol=1e-6)


@pytest.fixture
def bounded_params(num_rows: int = 10):
    """Parameters lying strictly inside the ``low``/``high`` bounds used by the constraint tests."""
    return {
        "x": np.linspace(2.0, 6.0, num_rows),
        "low": np.linspace(0.0, 1.0, num_rows),
        "high": np.linspace(7.0, 9.0, num_rows),
    }


@pytest.fixture
def unbounded_params(num_rows: int = 10):
    """Values on the unbounded (optimization) scale, over a range where float32 does not saturate.

    Far enough from zero the exponential underflows relative to the bound and the natural-scale value
    rounds onto the bound exactly (at negative values for a lower bound, positive for an upper one).
    For bounds of this magnitude that happens beyond roughly +/-14, so the range stays inside it; the
    saturating regime is covered by `unbounded_params_extreme`.

    """
    return {
        "x": np.linspace(-12.0, 12.0, num_rows),
        "low": np.linspace(0.0, 1.0, num_rows),
        "high": np.linspace(7.0, 9.0, num_rows),
    }


@pytest.fixture
def unbounded_params_extreme(num_rows: int = 10):
    """Values on the unbounded scale far enough out that float32 saturates onto the bound."""
    return {
        "x": np.linspace(-60.0, 60.0, num_rows),
        "low": np.linspace(0.0, 1.0, num_rows),
        "high": np.linspace(7.0, 9.0, num_rows),
    }


# `transform` maps the natural (bounded) scale onto the unbounded scale the optimizer works on, and
# `inverse` maps back. The bound is therefore enforced by `inverse`, not by `transform`.


@parameterize_params_wrapper
@pytest.mark.parametrize(("bound_kwargs", "bound_key"), [({"lower": "low"}, "low"), ({"lower": 1.5}, None)])
def test_parameter_constraint_lower_inverse_enforces_bound(
    params_wrapper: type,
    bound_kwargs: dict,
    bound_key: str | None,
    unbounded_params: dict,
):
    """Test that mapping any unbounded value back yields a value above the lower bound."""
    params = params_wrapper(unbounded_params)
    constraint = ParameterConstraint(parameter_names=["x"], **bound_kwargs)

    result = constraint.inverse(params)

    bound = ops.convert_to_numpy(result[bound_key]) if bound_key else bound_kwargs["lower"]
    np.testing.assert_array_less(bound, ops.convert_to_numpy(result["x"]))


@parameterize_params_wrapper
@pytest.mark.parametrize(("bound_kwargs", "bound_key"), [({"upper": "high"}, "high"), ({"upper": 8.5}, None)])
def test_parameter_constraint_upper_inverse_enforces_bound(
    params_wrapper: type,
    bound_kwargs: dict,
    bound_key: str | None,
    unbounded_params: dict,
):
    """Test that mapping any unbounded value back yields a value below the upper bound."""
    params = params_wrapper(unbounded_params)
    constraint = ParameterConstraint(parameter_names=["x"], **bound_kwargs)

    result = constraint.inverse(params)

    bound = ops.convert_to_numpy(result[bound_key]) if bound_key else bound_kwargs["upper"]
    np.testing.assert_array_less(ops.convert_to_numpy(result["x"]), bound)


@parameterize_params_wrapper
@pytest.mark.parametrize(
    ("bound_kwargs", "bound_key", "side"),
    [
        ({"lower": "low"}, "low", "lower"),
        ({"lower": 1.5}, None, "lower"),
        ({"upper": "high"}, "high", "upper"),
        ({"upper": 8.5}, None, "upper"),
    ],
)
def test_parameter_constraint_inverse_never_violates_bound(
    params_wrapper: type,
    bound_kwargs: dict,
    bound_key: str | None,
    side: str,
    unbounded_params_extreme: dict,
):
    """Test that even extreme unbounded values never map to the wrong side of the bound.

    This is the safety property an optimizer depends on: whatever it proposes, the model never sees a
    value that violates the constraint, and never a NaN. Far from the bound the exponential underflows
    in float32 and the result rounds onto the bound exactly, so the comparison is not strict here.

    """
    params = params_wrapper(unbounded_params_extreme)
    constraint = ParameterConstraint(parameter_names=["x"], **bound_kwargs)

    result = ops.convert_to_numpy(constraint.inverse(params)["x"])

    assert np.all(np.isfinite(result)), "Inverse must never produce NaN or infinity"

    bound = (
        ops.convert_to_numpy(params_wrapper(dict(unbounded_params_extreme))[bound_key])
        if bound_key
        else bound_kwargs[side]
    )

    if side == "lower":
        assert np.all(result >= bound), "Inverse produced a value below the lower bound"
    else:
        assert np.all(result <= bound), "Inverse produced a value above the upper bound"


@parameterize_params_wrapper
@pytest.mark.parametrize(
    "bound_kwargs",
    [
        {"lower": "low"},
        {"lower": 1.5},
        {"upper": "high"},
        {"upper": 8.5},
        {"lower": "low", "bound_fun": ops.square},
        {"upper": "high", "bound_fun": ops.square},
    ],
)
def test_parameter_constraint_round_trip(params_wrapper: type, bound_kwargs: dict, bounded_params: dict):
    """Test that inverse(transform(input)) == input for values strictly inside the bound."""
    params = params_wrapper(bounded_params)
    constraint = ParameterConstraint(parameter_names=["x"], **bound_kwargs)

    result = constraint.inverse(constraint.transform(params))

    np.testing.assert_allclose(
        ops.convert_to_numpy(result["x"]),
        ops.convert_to_numpy(bounded_params["x"]),
        # Loose enough for float32: a bound much larger than the value costs precision to cancellation
        rtol=1e-5,
        err_msg="Constraint does not round-trip",
    )


@parameterize_params_wrapper
@pytest.mark.parametrize(
    "bound_kwargs",
    [
        pytest.param({"lower": 2.0}, id="on-lower-bound"),
        pytest.param({"lower": 3.0}, id="below-lower-bound"),
        pytest.param({"upper": 6.0}, id="on-upper-bound"),
        pytest.param({"upper": 5.0}, id="above-upper-bound"),
    ],
)
def test_parameter_constraint_transform_rejects_values_outside_bound(
    params_wrapper: type,
    bound_kwargs: dict,
    bounded_params: dict,
):
    """Test that transforming a value on or beyond an open bound raises instead of returning an infinity."""
    params = params_wrapper(bounded_params)
    constraint = ParameterConstraint(parameter_names=["x"], **bound_kwargs)

    with pytest.raises(ValueError, match="strictly"):
        _ = constraint.transform(params)


@parameterize_params_wrapper
def test_parameter_constraint_bound_fun_applied(params_wrapper: type, bounded_params: dict):
    """Test that `bound_fun` is applied to the bound before it is used."""
    # low is in [0, 1], so low + 1 is in [1, 2] and x (in [2, 6]) is still strictly above it
    params = params_wrapper(dict(bounded_params))
    constraint = ParameterConstraint(parameter_names=["x"], lower="low", bound_fun=lambda b: b + 1.0)

    result = constraint.inverse(params)

    np.testing.assert_array_less(ops.convert_to_numpy(result["low"]) + 1.0, ops.convert_to_numpy(result["x"]))


def test_parameter_constraint_no_bound_error():
    """Test that providing neither bound returns an error."""
    with pytest.raises(ValueError, match="Either a lower or an upper bound"):
        _ = ParameterConstraint(parameter_names=["x"])


def test_parameter_constraint_lower_upper_error():
    """Test that providing lower and upper bound returns an error."""
    with pytest.raises(NotImplementedError):
        _ = ParameterConstraint(
            parameter_names=["x"],
            lower="y",
            upper="z",
        )


@parameterize_params_wrapper
def test_parameter_constraint_value_error(params_wrapper: type, params: dict):
    """Test that missing string bound names return an error."""
    params = params_wrapper(params)

    transform_lower = ParameterConstraint(
        parameter_names=["x"],
        lower="foo",
    )
    transform_upper = ParameterConstraint(
        parameter_names=["x"],
        upper="bar",
    )

    with pytest.raises(ValueError, match="dynamic"):
        _ = transform_lower.transform(params)

    with pytest.raises(ValueError, match="dynamic"):
        _ = transform_lower.inverse(params)

    with pytest.raises(ValueError, match="dynamic"):
        _ = transform_upper.transform(params)

    with pytest.raises(ValueError, match="dynamic"):
        _ = transform_upper.inverse(params)


@pytest.mark.float64
@parameterize_params_wrapper
def test_adapter(params_wrapper: type, bounded_params: dict):
    """Test that Adapter returns the correct object type and round-trips through mixed transforms."""
    adapter = Adapter(
        transforms=[
            ParameterTransform(["x"], ops.log, ops.exp),
            ParameterTransform(["high"], ops.sqrt, ops.square),
            # Applied after the log above, so this constrains log(x), which stays above 'low'
            ParameterConstraint(["x"], lower="low"),
        ],
    )

    params = params_wrapper(dict(bounded_params))

    result_transformed = adapter.transform(params)
    result_inverse = adapter.inverse(result_transformed)

    assert isinstance(result_transformed, params_wrapper)
    assert isinstance(result_inverse, params_wrapper)

    for name in ["x", "high"]:
        np.testing.assert_allclose(
            ops.convert_to_numpy(result_inverse[name]),
            ops.convert_to_numpy(bounded_params[name]),
            rtol=1e-6,
            err_msg=f"Adapter does not round-trip '{name}'",
        )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_adapter_dtype_is_passed_through(dtype: str, bounded_params: dict):
    """Test that the requested dtype, not the backend default, sets the precision of the returned frame."""
    adapter = Adapter([ParameterConstraint(["x"], lower="low")])

    params = pd.DataFrame(bounded_params).astype("float64")

    result = adapter.transform(params, dtype=dtype)

    assert all(result.dtypes == np.dtype(dtype))
    # 'high' takes part in no transformation, so it must come back exactly as it went in when the caller
    # asks for the dtype it holds its values in.
    if dtype == "float64":
        np.testing.assert_array_equal(result["high"].to_numpy(), bounded_params["high"])


def test_adapter_parameter_names_lists_dynamic_bounds_only():
    """Test that a dynamic bound is reported as a parameter name and a static (numeric) bound is not."""
    dynamic = Adapter([ParameterConstraint(["x"], lower="low"), ParameterConstraint(["y"], upper="high")])
    static = Adapter([ParameterConstraint(["x"], lower=1.5), ParameterConstraint(["y"], upper=8.5)])

    assert dynamic.parameter_names == ["x", "low", "y", "high"]
    assert static.parameter_names == ["x", "y"]


@parameterize_params_wrapper
def test_hrf_shape_constraint_round_trip(params_wrapper: type):
    """Test that values inside the library come back unchanged after transform and inverse."""
    hrf_shape = np.array([0.5, 7.0, 7.3, 9.5, 18.5])
    params = params_wrapper({"hrf_shape": hrf_shape})
    constraint = HRFShapeConstraint()

    params_inverse = constraint.inverse(constraint.transform(params, dtype="float64"), dtype="float64")

    # A tensor frame carries its own (default) dtype, which may be float32
    np.testing.assert_allclose(np.asarray(params_inverse["hrf_shape"]), hrf_shape, rtol=1e-5)


def test_hrf_shape_constraint_transform_matches_scaled_logit():
    """Test that the transform is the logit of the position as a fraction of the library."""
    params = pd.DataFrame({"hrf_shape": [7.0]})

    result = HRFShapeConstraint().transform(params, dtype="float64")

    assert result["hrf_shape"].iloc[0] == pytest.approx(np.log(7.0 / 12.0))


def test_hrf_shape_constraint_moves_ends_inside():
    """Test that starting values at the ends of the library are moved inside by the margin."""
    params = pd.DataFrame({"hrf_shape": [0.0, 19.0]})
    constraint = HRFShapeConstraint(margin=0.05)

    result = constraint.inverse(constraint.transform(params, dtype="float64"), dtype="float64")

    np.testing.assert_allclose(result["hrf_shape"], [0.05, 18.95])


def test_hrf_shape_constraint_inverse_stays_inside_library():
    """Test that any value on the unbounded scale maps into the library."""
    params = pd.DataFrame({"hrf_shape": [-50.0, -3.0, 0.0, 3.0, 50.0]})

    result = HRFShapeConstraint().inverse(params, dtype="float64")["hrf_shape"]

    assert np.all((result >= 0.0) & (result <= 19.0))  # noqa: PLR2004 (last library position)
    np.testing.assert_allclose(result.iloc[1:4], 19.0 / (1.0 + np.exp([3.0, 0.0, -3.0])))


@pytest.mark.parametrize("hrf_shape", [-1.0, -0.01, 19.01, 20.0])
def test_hrf_shape_constraint_rejects_values_outside_library(hrf_shape: float):
    """Test that starting values outside of the library are an error rather than being moved inside."""
    params = pd.DataFrame({"hrf_shape": [7.0, hrf_shape]})

    with pytest.raises(ValueError, match="between 0 and 19"):
        HRFShapeConstraint().transform(params)


@pytest.mark.parametrize("margin", [0.0, -0.1, 9.5, 10.0])
def test_hrf_shape_constraint_invalid_margin_raises(margin: float):
    """Test that a margin that would not leave room inside the library is rejected."""
    with pytest.raises(ValueError, match="margin"):
        HRFShapeConstraint(margin=margin)


def test_hrf_shape_constraint_leaves_other_parameters_unchanged():
    """Test that only 'hrf_shape' is transformed and that it is reported as the only parameter name."""
    params = pd.DataFrame({"hrf_shape": [7.0], "sigma": [1.5]})
    adapter = Adapter([HRFShapeConstraint()])

    result = adapter.transform(params, dtype="float64")

    assert result["sigma"].iloc[0] == 1.5  # noqa: PLR2004 (unchanged input value)
    assert adapter.parameter_names == ["hrf_shape"]
