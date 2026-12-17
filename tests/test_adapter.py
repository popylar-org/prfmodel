"""Tests for adapter and transformations."""

from collections.abc import Callable
import numpy as np
import pandas as pd
import pytest
from keras import ops
from prfmodel.fitters.adapter import Adapter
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
    frame = params_wrapper(params)

    result_transformed = transform.transform(frame)
    result_inverse = transform.inverse(frame)

    for param in transform.parameter_names:
        ref_transformed = ops.convert_to_numpy(transform.transform_fun(frame[param]))
        result_transformed_param = ops.convert_to_numpy(result_transformed[param])
        np.testing.assert_allclose(
            result_transformed_param,
            ref_transformed,
            equal_nan=True,
            err_msg="Transform does not give correct results",
        )

        ref_inverse = ops.convert_to_numpy(transform.inverse_fun(frame[param]))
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
    frame = params_wrapper(params)
    transform = ParameterTransform(["z"], ops.log, ops.exp)
    result_transformed = transform.transform(frame)
    result_inverse = transform.inverse(result_transformed)

    np.testing.assert_allclose(ops.convert_to_numpy(result_inverse["z"]), ops.convert_to_numpy(frame["z"]))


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
    frame = pd.DataFrame(params)
    transform = ParameterTransform(["z"], transform_fun, inverse_fun)

    result_transformed = transform.transform(frame, dtype="float32")
    result_inverse = transform.inverse(result_transformed, dtype="float32")

    for result in (result_transformed, result_inverse):
        assert isinstance(result, pd.DataFrame)
        assert isinstance(result["z"].to_numpy(), np.ndarray)
        pd.testing.assert_frame_equal(result[["x", "y"]], frame[["x", "y"]])

    np.testing.assert_allclose(result_transformed["z"].to_numpy(), np.log(frame["z"].to_numpy()), rtol=1e-6)
    np.testing.assert_allclose(result_inverse["z"].to_numpy(), frame["z"].to_numpy(), rtol=1e-6)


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


@parameterize_params_wrapper
@pytest.mark.parametrize(
    "bound_kwargs",
    [
        pytest.param({"lower": 1.5, "upper": 8.5}, id="static"),
        pytest.param({"lower": "low", "upper": "high"}, id="dynamic"),
        pytest.param({"lower": 1.5, "upper": "high"}, id="mixed"),
        # Shifts low (0 to 1) and high (7 to 9) up by 0.5, which keeps x (2 to 6) strictly between them
        pytest.param({"lower": "low", "upper": "high", "bound_fun": lambda b: b + 0.5}, id="bound-fun"),
    ],
)
def test_parameter_constraint_both_round_trip(params_wrapper: type, bound_kwargs: dict, bounded_params: dict):
    """Test that inverse(transform(input)) == input for values strictly between two bounds."""
    params = params_wrapper(bounded_params)
    constraint = ParameterConstraint(parameter_names=["x"], **bound_kwargs)

    result = constraint.inverse(constraint.transform(params))

    np.testing.assert_allclose(
        ops.convert_to_numpy(result["x"]),
        bounded_params["x"],
        rtol=1e-5,
        err_msg="Constraint with two bounds does not round-trip",
    )


def test_parameter_constraint_both_transform_matches_scaled_logit():
    """Test that the transform is the logit of the position between the bounds."""
    params = pd.DataFrame({"x": [0.5]})
    constraint = ParameterConstraint(parameter_names=["x"], lower=0.0, upper=2.0)

    result = constraint.transform(params, dtype="float64")

    assert result["x"].iloc[0] == pytest.approx(np.log(0.5 / 1.5))


@parameterize_params_wrapper
@pytest.mark.parametrize(
    ("bound_kwargs", "lower_key", "upper_key"),
    [
        pytest.param({"lower": 1.5, "upper": 8.5}, None, None, id="static"),
        pytest.param({"lower": "low", "upper": "high"}, "low", "high", id="dynamic"),
    ],
)
def test_parameter_constraint_both_inverse_never_violates_bounds(
    params_wrapper: type,
    bound_kwargs: dict,
    lower_key: str | None,
    upper_key: str | None,
    unbounded_params_extreme: dict,
):
    """Test that any value on the unbounded scale maps between the bounds, and never to a NaN."""
    params = params_wrapper(unbounded_params_extreme)
    constraint = ParameterConstraint(parameter_names=["x"], **bound_kwargs)

    result = ops.convert_to_numpy(constraint.inverse(params)["x"])

    lower = unbounded_params_extreme[lower_key] if lower_key else bound_kwargs["lower"]
    upper = unbounded_params_extreme[upper_key] if upper_key else bound_kwargs["upper"]

    assert np.all(np.isfinite(result)), "Inverse must never produce NaN or infinity"
    # Far out on the unbounded scale the logistic function rounds onto a bound, so the comparison is not strict
    assert np.all(result >= lower), "Inverse produced a value below the lower bound"
    assert np.all(result <= upper), "Inverse produced a value above the upper bound"


def test_parameter_constraint_both_inverse_matches_scaled_logistic():
    """Test that the inverse is the logistic function stretched and shifted to the bounds."""
    params = pd.DataFrame({"x": [-3.0, 0.0, 3.0]})
    constraint = ParameterConstraint(parameter_names=["x"], lower=1.0, upper=3.0)

    result = constraint.inverse(params, dtype="float64")["x"]

    np.testing.assert_allclose(result, 1.0 + 2.0 / (1.0 + np.exp([3.0, 0.0, -3.0])))


def test_parameter_constraint_both_moves_values_on_bounds_inside():
    """Test that values on a bound are moved inside by the margin, as a fraction of the distance between bounds."""
    params = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    constraint = ParameterConstraint(parameter_names=["x"], lower=1.0, upper=3.0, margin=0.05)

    result = constraint.inverse(constraint.transform(params, dtype="float64"), dtype="float64")

    # The margin is 0.05 of the distance of 2 between the bounds
    np.testing.assert_allclose(result["x"], [1.1, 2.0, 2.9])


@parameterize_params_wrapper
@pytest.mark.parametrize("value", [1.0, 3.0])
def test_parameter_constraint_both_rejects_values_on_bounds_by_default(params_wrapper: type, value: float):
    """Test that without a margin, values on a bound raise because the bounds are open, as with a single bound."""
    params = params_wrapper({"x": np.array([2.0, value])})
    constraint = ParameterConstraint(parameter_names=["x"], lower=1.0, upper=3.0)

    with pytest.raises(ValueError, match="strictly between"):
        _ = constraint.transform(params)


def test_parameter_constraint_both_without_margin_keeps_values_close_to_bounds():
    """Test that without a margin, values close to (but not on) a bound are not moved."""
    params = pd.DataFrame({"x": [1.0001, 2.9999]})
    constraint = ParameterConstraint(parameter_names=["x"], lower=1.0, upper=3.0)

    result = constraint.inverse(constraint.transform(params, dtype="float64"), dtype="float64")

    np.testing.assert_allclose(result["x"], [1.0001, 2.9999])


@parameterize_params_wrapper
@pytest.mark.parametrize("value", [0.5, 3.5])
def test_parameter_constraint_both_rejects_values_beyond_bounds(params_wrapper: type, value: float):
    """Test that values beyond a bound are an error rather than being moved inside."""
    params = params_wrapper({"x": np.array([2.0, value])})
    constraint = ParameterConstraint(parameter_names=["x"], lower=1.0, upper=3.0)

    with pytest.raises(ValueError, match="between 1 and 3"):
        _ = constraint.transform(params)


def test_parameter_constraint_both_static_bounds_in_wrong_order_error():
    """Test that a static lower bound that is not below the static upper bound is rejected."""
    with pytest.raises(ValueError, match="must be less than the upper bound"):
        _ = ParameterConstraint(parameter_names=["x"], lower=3.0, upper=1.0)


@parameterize_params_wrapper
def test_parameter_constraint_both_dynamic_bounds_in_wrong_order_error(params_wrapper: type, bounded_params: dict):
    """Test that dynamic bounds in the wrong order are rejected when the starting values are transformed.

    The check is only in `transform`: `inverse` runs inside the compiled fitting step, where checks that depend on
    tensor values are not possible.

    """
    # 'high' is above 'low' in every row, so swapping them puts the bounds in the wrong order
    params = params_wrapper(bounded_params)
    constraint = ParameterConstraint(parameter_names=["x"], lower="high", upper="low")

    with pytest.raises(ValueError, match="must be less than the upper bound"):
        _ = constraint.transform(params)


@pytest.mark.parametrize("margin", [-0.1, 0.0, 0.5, 1.0])
def test_parameter_constraint_both_invalid_margin_error(margin: float):
    """Test that a margin that would not move values or not leave room between the bounds is rejected."""
    with pytest.raises(ValueError, match="margin"):
        _ = ParameterConstraint(parameter_names=["x"], lower=0.0, upper=1.0, margin=margin)


@pytest.mark.parametrize("bound_kwargs", [{"lower": 0.0}, {"upper": 1.0}])
def test_parameter_constraint_margin_with_one_bound_error(bound_kwargs: dict):
    """Test that a margin is rejected for a constraint with a single bound, where values on the bound raise."""
    with pytest.raises(ValueError, match="only applies"):
        _ = ParameterConstraint(parameter_names=["x"], margin=0.01, **bound_kwargs)


@parameterize_params_wrapper
def test_parameter_constraint_both_missing_dynamic_bound_error(params_wrapper: type, params: dict):
    """Test that a missing dynamic bound is an error for a constraint with two bounds."""
    frame = params_wrapper(params)
    constraint = ParameterConstraint(parameter_names=["x"], lower=0.0, upper="bar")

    with pytest.raises(ValueError, match="dynamic"):
        _ = constraint.transform(frame)

    with pytest.raises(ValueError, match="dynamic"):
        _ = constraint.inverse(frame)


@parameterize_params_wrapper
def test_parameter_constraint_value_error(params_wrapper: type, params: dict):
    """Test that missing string bound names return an error."""
    frame = params_wrapper(params)

    transform_lower = ParameterConstraint(
        parameter_names=["x"],
        lower="foo",
    )
    transform_upper = ParameterConstraint(
        parameter_names=["x"],
        upper="bar",
    )

    with pytest.raises(ValueError, match="dynamic"):
        _ = transform_lower.transform(frame)

    with pytest.raises(ValueError, match="dynamic"):
        _ = transform_lower.inverse(frame)

    with pytest.raises(ValueError, match="dynamic"):
        _ = transform_upper.transform(frame)

    with pytest.raises(ValueError, match="dynamic"):
        _ = transform_upper.inverse(frame)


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

    # Checked in one expression, because 'params_wrapper' is a plain 'type', and an isinstance check against it
    # would narrow 'result_inverse' to 'object', which cannot be indexed below
    assert all(isinstance(result, params_wrapper) for result in (result_transformed, result_inverse))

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

    both_dynamic = Adapter([ParameterConstraint(["x"], lower="low", upper="high")])
    both_static = Adapter([ParameterConstraint(["x"], lower=1.5, upper=8.5)])

    assert both_dynamic.parameter_names == ["x", "low", "high"]
    assert both_static.parameter_names == ["x"]


@pytest.mark.parametrize(
    "transform",
    [
        ParameterTransform(["x"], transform_fun=ops.log, inverse_fun=ops.exp),
        ParameterConstraint(["x"], lower=0.5),
    ],
)
def test_adapter_accepts_single_transform(transform: ParameterTransform):
    """Test that a single transformation passed without a list behaves like a list with one element."""
    params = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    single = Adapter(transform)
    listed = Adapter([transform])

    assert single.transforms == [transform]
    assert single.parameter_names == listed.parameter_names
    np.testing.assert_allclose(single.transform(params)["x"], listed.transform(params)["x"])
    np.testing.assert_allclose(single.inverse(single.transform(params))["x"], params["x"])
