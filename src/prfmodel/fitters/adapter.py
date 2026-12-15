"""Adapters and parameter transformations.

This module contains functionality to transform parameters during model fitting
(e.g., to optimize a parameter on the log scale). Currently, this is only implemented for SGD.

"""

from collections.abc import Callable
from collections.abc import Sequence
from typing import TypeVar
from typing import cast
import numpy as np
import pandas as pd
from keras import ops
from prfmodel._docstring import doc
from prfmodel._repr import format_repr
from prfmodel.typing import Tensor
from prfmodel.utils import TensorFrame

P = TypeVar("P", pd.DataFrame, TensorFrame)


def _apply_to_dataframe_column(fun: Callable, column: pd.Series, dtype: str | None) -> np.ndarray:
    """Apply `fun` to a dataframe column and return a NumPy array that can be stored back in the dataframe.

    The function receives the column itself, so it can be a NumPy function or a :mod:`keras.ops` function.
    A :mod:`keras.ops` function returns a backend tensor, which can live on an accelerator (e.g., a CUDA or
    Apple MPS device). Pandas copies whatever is assigned to a column through NumPy, which fails for tensors that
    are not on the host, so the result is converted to a NumPy array first.

    The column is cast to `dtype` (if given) before `fun` is applied, so that a :mod:`keras.ops` function computes at
    the caller's precision rather than at the column's. This matters for float64 columns (the pandas default) on
    devices without float64 support, such as Apple MPS.

    """
    if dtype is not None:
        column = column.astype(np.dtype(dtype))

    return ops.convert_to_numpy(fun(column))


class ParameterTransform:
    """
    Apply transformations to parameters.

    Transforms parameter values using a custom function. Applies a custom function to invert the transformation.

    Parameters
    ----------
    parameter_names : Sequence of str
        Names of parameters to be transformed.
    transform_fun : Callable
        Function to apply to parameters for the transformation. During model fitting, parameters will be
        optimized on the scale of the transformation (e.g., for a log-transformation, parameters will be
        optimized on the log-scale).
    inverse_fun : Callable
        Function to apply to parameters for the inverse transformation. Should be the inverse of `transform_fun`
        or the identity function (e.g., `lambda x: x`). During model fitting, model predictions will
        be made using parameters on the scale of the inverse transformation (e.g., for a log-transformation, model
        predictions will be made with parameters on the natural scale).

    Notes
    -----
    Instances of this class can be used inside an :class:`~prfmodel.fitters.adapter.Adapter` object to transform
    specific parameters during model fitting.

    When using the transform within stochastic gradient descent, the transform and inverse functions should allow for
    gradient tracking (e.g., by using functions from the `keras.ops` module).

    Examples
    --------
    Log-transform parameters.

    >>> import numpy as np
    >>> import pandas as pd
    >>> params = pd.DataFrame({
    ...     "x": np.arange(1, 5)
    ... })
    >>> transform = ParameterTransform(
    ...     parameter_names=["x"],
    ...     transform_fun=np.log,
    ...     inverse_fun=np.exp,
    ... )
    >>> params_transformed = transform.transform(params)
    >>> print(params_transformed)  # doctest: +NORMALIZE_WHITESPACE
              x
    0  0.000000
    1  0.693147
    2  1.098612
    3  1.386294

    Inverse transformation returns the original parameters for finite values.

    >>> params_inverse = transform.inverse(params_transformed)
    >>> assert all(params_inverse == params)

    """

    def __init__(self, parameter_names: Sequence[str], transform_fun: Callable, inverse_fun: Callable):
        self.parameter_names = parameter_names
        self.transform_fun = transform_fun
        self.inverse_fun = inverse_fun

    def __repr__(self) -> str:
        """Create a string representation that shows the constructor arguments."""
        return format_repr(self)

    @doc
    def transform(self, parameters: P, dtype: str | None = None) -> P:
        """
        Apply the transformation.

        Parameters
        ----------
        %(parameters)s
        dtype : str, optional
            Dtype to compute the transformation in. For a dataframe, the columns in `parameter_names` are cast to it
            before the transformation is applied, and the other columns are left untouched. If `None`, the columns
            are used as they come in. Ignored for a :class:`~prfmodel.utils.TensorFrame`, which carries its own.

        Returns
        -------
        pd.DataFrame
            Dataframe with the transformation applied to the parameters specified in `parameter_names`.

        """
        parameters = parameters.copy()

        for param in self.parameter_names:
            if isinstance(parameters, pd.DataFrame):
                parameters[param] = _apply_to_dataframe_column(self.transform_fun, parameters[param], dtype)
            else:
                parameters[param] = self.transform_fun(parameters[param])

        return parameters

    @doc
    def inverse(self, parameters: P, dtype: str | None = None) -> P:
        """
        Apply the inverse transformation.

        Parameters
        ----------
        %(parameters)s
        dtype : str, optional
            Dtype to compute the inverse transformation in, in the same way as in :meth:`transform`.

        Returns
        -------
        pd.DataFrame
            Dataframe with the inverse transformation applied to the parameters specified in `parameter_names`.

        """
        parameters = parameters.copy()

        for param in self.parameter_names:
            if isinstance(parameters, pd.DataFrame):
                parameters[param] = _apply_to_dataframe_column(self.inverse_fun, parameters[param], dtype)
            else:
                parameters[param] = self.inverse_fun(parameters[param])

        return parameters


class ParameterConstraint(ParameterTransform):
    r"""
    Constrain parameters to a lower bound, an upper bound, or both.

    Maps a bounded parameter onto an unbounded scale that a gradient-based optimizer can explore freely, and maps it
    back onto the bounded scale to make model predictions. :meth:`transform` takes a value on the natural (bounded)
    scale and returns its unbounded counterpart; :meth:`inverse` does the reverse. This is the same direction
    convention as :class:`ParameterTransform`, and it is what makes the bound hold: because :meth:`inverse` is
    applied before every model prediction, the model can only ever see values that satisfy the constraint, no matter
    where the optimizer moves.

    Parameters
    ----------
    parameter_names : Sequence of str
        Names of parameters to be transformed.
    lower : str or float, optional
        Lower bound of parameter constraint. If the argument has type `str`, it will use another parameter as the
        dynamic lower bound. An argument of type `float` will be used as a static lower bound.
    upper : str or float, optional
        Upper bound of parameter constraint. If the argument has type `str`, it will use another parameter as the
        dynamic upper bound. An argument of type `float` will be used as a static upper bound.
    bound_fun : Callable, optional
        Function to apply to the lower and upper bound before applying the constraint.
    margin : float, optional
        Only for a constraint with both a lower and an upper bound. If given, starting values closer to a bound than
        `margin` times the distance between the bounds (including values exactly on a bound) are moved to that
        distance inside, for example, grid search estimates at the edge of the grid. Must be greater than 0 and less
        than 0.5; 0.001 is a good choice in most cases. If `None` (the default), starting values must lie strictly
        between the bounds, as with a single bound. See Notes.

    Raises
    ------
    ValueError
        If neither a lower nor an upper bound is given, if both bounds are numbers and the lower bound is not less
        than the upper bound, if `margin` is outside of its range, or if `margin` is given with only one bound.

    Notes
    -----
    Instances of this class can be used inside an :class:`~prfmodel.fitters.adapter.Adapter` object to constrain
    specific parameters during model fitting.

    **One bound.** The constraint uses an exponential transformation. With a lower bound :math:`L`, the two
    directions are:

    .. math::

        \mathrm{transform}(x) = \log(x - L), \qquad \mathrm{inverse}(u) = e^{u} + L

    and with an upper bound :math:`U`:

    .. math::

        \mathrm{transform}(x) = -\log(U - x), \qquad \mathrm{inverse}(u) = -e^{-u} + U

    The bound is **open**: :meth:`transform` requires values that strictly satisfy the constraint and raises a
    :class:`ValueError` otherwise, because a value sitting exactly on the bound has no finite counterpart on the
    unbounded scale. Starting values must therefore be chosen strictly inside the bound, not on it.

    **Both bounds.** The constraint uses a scaled logit transformation, whose inverse is a scaled logistic function
    (sigmoid). The logistic function maps any number into the range from 0 to 1, which is stretched and shifted to
    the range from :math:`L` to :math:`U`:

    .. math::

        \mathrm{transform}(x) = \log\frac{x - L}{U - x}, \qquad
        \mathrm{inverse}(u) = L + \frac{U - L}{1 + e^{-u}}

    For example, with :math:`L = 0` and :math:`U = 2`, the value 0.5 lies a quarter of the way between the bounds
    and corresponds to :math:`u = \log(0.5 / 1.5) = -1.1` on the unbounded scale. As with a single bound, the bounds
    are **open**: they have no finite counterpart on the unbounded scale, so by default :meth:`transform` raises a
    :class:`ValueError` for starting values on or beyond a bound.

    Starting values on a bound are common after a grid search whose grid includes the bounds. Instead of moving
    them inside by hand, set `margin`: :meth:`transform` then moves starting values that lie within the margin of a
    bound slightly inside. This is a numerical fix, not a change of the bounds: close to a bound, the logistic
    function is so flat that the gradient almost vanishes, so the margin should be small but not tiny. Values
    beyond a bound still raise.

    :meth:`inverse` accepts any finite value on the unbounded scale and maps it to a value that satisfies the bounds.
    This lets an optimizer explore freely without ever handing the model an invalid parameter. Note that in finite
    precision the exponential eventually underflows relative to the bound, so a value far enough out rounds onto the
    bound exactly rather than merely approaching it (beyond roughly 15 units for a bound of order 1 in `float32`). The
    bound is never crossed, but a parameter can become numerically equal to it, so a lower bound of exactly ``0.0``
    on a parameter that is divided by, such as a Gaussian width, is better set to a small positive value.

    Examples
    --------
    Constrain a parameter to be greater than another parameter.

    >>> import numpy as np
    >>> import pandas as pd
    >>> params = pd.DataFrame({
    ...     "x": np.array([0.5, 1.0, 1.5]),
    ...     "lower_bound": np.array([0.1, 0.2, 0.3])
    ... })
    >>> constraint = ParameterConstraint(
    ...     parameter_names=["x"],
    ...     lower="lower_bound",
    ... )
    >>> params_transformed = constraint.transform(params)
    >>> params_inverse = constraint.inverse(params_transformed)
    >>> assert np.allclose(params_inverse["x"], params["x"])

    Constrain a parameter to be greater than a fixed value.

    >>> constraint = ParameterConstraint(
    ...     parameter_names=["x"],
    ...     lower=0.0,
    ... )
    >>> params_transformed = constraint.transform(params)
    >>> params_inverse = constraint.inverse(params_transformed)
    >>> assert np.allclose(params_inverse["x"], params["x"])

    The transformed values are unbounded, and mapping any of them back always satisfies the constraint. This is what
    an optimizer relies on: it can propose any real number and still yield a valid parameter.

    >>> anywhere = pd.DataFrame({"x": np.array([-50.0, 0.0, 50.0])})
    >>> bool(np.all(constraint.inverse(anywhere)["x"] > 0.0))
    True

    Constrain a parameter to be greater than the square of another parameter.

    >>> constraint = ParameterConstraint(
    ...     parameter_names=["x"],
    ...     lower="lower_bound",
    ...     bound_fun=lambda x: x**2
    ... )
    >>> params_transformed = constraint.transform(params)
    >>> params_inverse = constraint.inverse(params_transformed)
    >>> assert np.allclose(params_inverse["x"], params["x"])

    Constrain a parameter to lie between two fixed values. By default, starting values on a bound raise an error.

    >>> params = pd.DataFrame({"n": np.array([0.0, 0.5, 2.0])})
    >>> constraint = ParameterConstraint(parameter_names=["n"], lower=0.0, upper=2.0)
    >>> constraint.transform(params)  # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    ValueError: Parameter 'n' must lie strictly between 0 and 2, ...

    With a margin, values inside the bounds are unchanged after a round trip, and values on a bound are moved
    inside by the margin (here 0.01 of the distance between the bounds).

    >>> constraint = ParameterConstraint(parameter_names=["n"], lower=0.0, upper=2.0, margin=0.01)
    >>> params_inverse = constraint.inverse(constraint.transform(params, dtype="float64"), dtype="float64")
    >>> print(params_inverse.round(2))  # doctest: +NORMALIZE_WHITESPACE
          n
    0  0.02
    1  0.50
    2  1.98

    """

    def __init__(
        self,
        parameter_names: Sequence[str],
        lower: str | float | None = None,
        upper: str | float | None = None,
        bound_fun: Callable | None = None,
        margin: float | None = None,
    ):
        # 'transform' maps the natural (bounded) scale onto the unbounded scale the optimizer works on,
        # 'inverse' maps back onto the natural scale that model predictions are made with
        transform_fun = ops.log
        inverse_fun = ops.exp

        super().__init__(parameter_names, transform_fun, inverse_fun)

        if lower is None and upper is None:
            msg = "Either a lower or an upper bound must be provided"
            raise ValueError(msg)

        is_two_sided = lower is not None and upper is not None

        # Only static (numeric) bounds can be checked here; dynamic bounds are checked in 'transform'
        if isinstance(lower, (int, float)) and isinstance(upper, (int, float)) and not lower < upper:
            msg = f"The lower bound {lower!r} must be less than the upper bound {upper!r}"
            raise ValueError(msg)

        if margin is not None:
            if not is_two_sided:
                msg = "Argument 'margin' only applies to a constraint with both a lower and an upper bound"
                raise ValueError(msg)

            if not 0.0 < margin < 0.5:  # noqa: PLR2004 (half the distance between the bounds)
                msg = f"Argument 'margin' must be greater than 0 and less than 0.5, but is {margin}"
                raise ValueError(msg)

        self.lower = lower
        self.upper = upper
        self.margin = margin

        # Keep the argument for the string representation, which should not show the internal default function
        self._bound_fun_arg = bound_fun

        if bound_fun is None:

            def identity(x: float | Tensor | None) -> float | Tensor | None:
                return x

            bound_fun = identity

        self.bound_fun = bound_fun

    def __repr__(self) -> str:
        """Create a string representation that shows the constructor arguments."""
        return format_repr(self, bound_fun=self._bound_fun_arg)

    def _check_bound_name(self, bound: str | float | None, parameters: TensorFrame) -> None:
        if isinstance(bound, str) and bound not in parameters.columns:
            msg = f"Parameters must contain the parameterized (dynamic) bound {bound}"
            raise ValueError(msg)

    def _check_strictly_inside(self, param: str, distance: Tensor) -> None:
        """Check that a parameter is strictly inside its bound before taking a logarithm.

        `distance` is the signed gap to the bound, which must be positive. A value on the bound has no finite
        counterpart on the unbounded scale, so this raises rather than silently producing an infinity that would
        surface much later as a NaN loss.

        """
        if not ops.all(ops.convert_to_tensor(distance) > 0.0):
            bound_name, bound = ("lower", self.lower) if self.lower is not None else ("upper", self.upper)
            msg = (
                f"Parameter '{param}' must be strictly {'greater' if bound_name == 'lower' else 'less'} than its "
                f"{bound_name} bound {bound!r}, but at least one value lies on or beyond it. The bound is open, so "
                f"choose starting values strictly inside it."
            )
            raise ValueError(msg)

    def _transform_lower(self, parameters: TensorFrame) -> TensorFrame:
        self._check_bound_name(self.lower, parameters)
        parameters = parameters.copy()

        bound = parameters[self.lower] if isinstance(self.lower, str) else self.lower
        # The bound cannot be None here: this method only runs when a lower bound was given, and
        # `__init__` rejects a constraint with no bound at all. `cast` tells the type checker that.
        lower = cast("Tensor | float", self.bound_fun(bound))

        for param in self.parameter_names:
            distance = parameters[param] - lower
            self._check_strictly_inside(param, distance)
            parameters[param] = self.transform_fun(distance)

        return parameters

    def _transform_upper(self, parameters: TensorFrame) -> TensorFrame:
        self._check_bound_name(self.upper, parameters)
        parameters = parameters.copy()

        bound = parameters[self.upper] if isinstance(self.upper, str) else self.upper
        # Cast for the same reason as in `_transform_lower`: an upper bound is guaranteed here.
        upper = cast("Tensor | float", self.bound_fun(bound))

        for param in self.parameter_names:
            distance = upper - parameters[param]
            self._check_strictly_inside(param, distance)
            parameters[param] = -self.transform_fun(distance)

        return parameters

    def _inverse_lower(self, parameters: TensorFrame) -> TensorFrame:
        self._check_bound_name(self.lower, parameters)
        parameters = parameters.copy()

        lower = parameters[self.lower] if isinstance(self.lower, str) else self.lower
        lower = self.bound_fun(lower)

        for param in self.parameter_names:
            parameters[param] = self.inverse_fun(parameters[param]) + lower

        return parameters

    def _inverse_upper(self, parameters: TensorFrame) -> TensorFrame:
        self._check_bound_name(self.upper, parameters)
        parameters = parameters.copy()

        upper = parameters[self.upper] if isinstance(self.upper, str) else self.upper
        upper = self.bound_fun(upper)

        for param in self.parameter_names:
            parameters[param] = -self.inverse_fun(-parameters[param]) + upper

        return parameters

    @staticmethod
    def _describe_bound(bound: str | float | None) -> str:
        """Describe a bound for an error message: a number as is, a dynamic bound by its parameter name."""
        return f"'{bound}'" if isinstance(bound, str) else f"{bound:g}"

    def _get_both_bounds(self, parameters: TensorFrame) -> tuple[Tensor | float, Tensor | float]:
        """Return the lower and upper bound after `bound_fun`."""
        self._check_bound_name(self.lower, parameters)
        self._check_bound_name(self.upper, parameters)

        lower = parameters[self.lower] if isinstance(self.lower, str) else self.lower
        upper = parameters[self.upper] if isinstance(self.upper, str) else self.upper
        # Both bounds are guaranteed here: this method only runs for a constraint with two bounds
        lower = cast("Tensor | float", self.bound_fun(lower))
        upper = cast("Tensor | float", self.bound_fun(upper))

        return lower, upper

    def _transform_both(self, parameters: TensorFrame) -> TensorFrame:
        lower, upper = self._get_both_bounds(parameters)

        # Static bounds are checked in '__init__', but dynamic bounds (or 'bound_fun') can still be in the wrong
        # order. This is checked here and not in 'inverse', which runs inside the compiled fitting step, where a
        # check that depends on tensor values is not possible.
        if not ops.all(ops.convert_to_tensor(upper - lower) > 0.0):
            msg = (
                f"The lower bound {self._describe_bound(self.lower)} must be less than the upper bound "
                f"{self._describe_bound(self.upper)} for every unit"
            )
            raise ValueError(msg)

        parameters = parameters.copy()

        for param in self.parameter_names:
            values = parameters[param]

            # Values beyond a bound are an error rather than being moved inside like values close to a bound
            if not ops.all((values >= lower) & (values <= upper)):
                msg = (
                    f"Parameter '{param}' must be between {self._describe_bound(self.lower)} and "
                    f"{self._describe_bound(self.upper)}, but at least one value lies beyond a bound"
                )
                raise ValueError(msg)

            # Only on request: move values close to a bound (including values on it) inside by the margin
            if self.margin is not None:
                offset = self.margin * (upper - lower)
                values = ops.minimum(ops.maximum(values, lower + offset), upper - offset)

            # Without a margin, values on a bound stay where they are and have no finite counterpart
            if not ops.all(ops.minimum(values - lower, upper - values) > 0.0):
                msg = (
                    f"Parameter '{param}' must lie strictly between {self._describe_bound(self.lower)} and "
                    f"{self._describe_bound(self.upper)}, but at least one value lies on a bound. The bounds are "
                    f"open, so choose starting values strictly inside them or set 'margin' to move them inside."
                )
                raise ValueError(msg)

            parameters[param] = self.transform_fun((values - lower) / (upper - values))

        return parameters

    def _inverse_both(self, parameters: TensorFrame) -> TensorFrame:
        lower, upper = self._get_both_bounds(parameters)
        parameters = parameters.copy()

        for param in self.parameter_names:
            parameters[param] = lower + (upper - lower) * ops.sigmoid(parameters[param])

        return parameters

    def _transform_tensor_frame(self, parameters: TensorFrame) -> TensorFrame:
        if self.lower is not None and self.upper is not None:
            return self._transform_both(parameters)
        if self.lower is not None:
            return self._transform_lower(parameters)
        return self._transform_upper(parameters)

    def _inverse_tensor_frame(self, parameters: TensorFrame) -> TensorFrame:
        if self.lower is not None and self.upper is not None:
            return self._inverse_both(parameters)
        if self.lower is not None:
            return self._inverse_lower(parameters)
        return self._inverse_upper(parameters)

    @doc
    def transform(self, parameters: P, dtype: str | None = None) -> P:
        """
        Map bounded parameters onto the unbounded scale.

        Takes parameters on their natural scale, where the bound holds, and returns their counterparts on the
        unbounded scale that a gradient-based optimizer works on. Use :meth:`inverse` for the reverse direction.

        Parameters
        ----------
        %(parameters)s
        %(dtype)s A dataframe is converted column by column, so a dtype narrower than
            its values rounds every column, including the ones this transformation leaves untouched. Pass the dtype
            the caller computes in. Ignored for a :class:`~prfmodel.utils.TensorFrame`, which carries its own.

        Returns
        -------
        pd.DataFrame
            Dataframe with the parameters in `parameter_names` mapped onto the unbounded scale.

        Raises
        ------
        ValueError
            If a dynamic bound is not a column in `parameters`, if a dynamic lower bound is not less than its upper
            bound, or if any value in `parameter_names` lies on or beyond its bound, because the bounds are open.
            With two bounds and a `margin`, values on or close to a bound are moved inside instead (see
            :class:`ParameterConstraint`).

        """
        if isinstance(parameters, pd.DataFrame):
            tensor_frame = TensorFrame(parameters.to_dict(orient="list"), dtype=dtype)
        else:
            tensor_frame = parameters

        tensor_frame = self._transform_tensor_frame(tensor_frame)

        if isinstance(parameters, pd.DataFrame):
            return tensor_frame.to_dataframe()

        return tensor_frame

    @doc
    def inverse(self, parameters: P, dtype: str | None = None) -> P:
        """
        Map unbounded parameters back onto the bounded natural scale.

        Takes parameters on the unbounded scale the optimizer works on and returns their counterparts on the natural
        scale, where the bound is guaranteed to hold for any finite input. This is the direction applied before every
        model prediction, which is what enforces the constraint during fitting.

        Parameters
        ----------
        %(parameters)s
        %(dtype)s A dataframe is converted column by column, so a dtype narrower than
            its values rounds every column, including the ones this transformation leaves untouched. Pass the dtype
            the caller computes in. Ignored for a :class:`~prfmodel.utils.TensorFrame`, which carries its own.

        Returns
        -------
        pd.DataFrame
            Dataframe with the parameters in `parameter_names` mapped onto the natural scale, satisfying the bound.

        Raises
        ------
        ValueError
            If a dynamic bound is not a column in `parameters`.

        """
        if isinstance(parameters, pd.DataFrame):
            tensor_frame = TensorFrame(parameters.to_dict(orient="list"), dtype=dtype)
        else:
            tensor_frame = parameters

        tensor_frame = self._inverse_tensor_frame(tensor_frame)

        if isinstance(parameters, pd.DataFrame):
            return tensor_frame.to_dataframe()

        return tensor_frame


class Adapter:
    """Apply a series of transformations to parameters.

    Applies transformations sequentially to different parameters. This can be useful for model fitting to optimize
    parameters on a different scale instead of their natural one.

    Parameters
    ----------
    transforms : ParameterTransform or list of ParameterTransform, optional
        A list of :class:`~prfmodel.fitters.adapter.ParameterTransform` or
        :class:`~prfmodel.fitters.adapter.ParameterConstraint` objects that will be applied in the given order. A
        single transformation can also be passed on its own, without a list. If `None`, no transformations will be
        applied.

    Examples
    --------
    Apply multiple transformations to different parameters.

    >>> import numpy as np
    >>> import pandas as pd
    >>> params = pd.DataFrame({
    ...     "x": np.arange(1, 5),
    ...     "y": np.arange(2, 6)
    ... })
    >>> transform_x = ParameterTransform(
    ...     parameter_names=["x"],
    ...     transform_fun=np.log,
    ...     inverse_fun=np.exp,
    ... )
    >>> transform_y = ParameterTransform(
    ...     parameter_names=["y"],
    ...     transform_fun=np.sqrt,
    ...     inverse_fun=np.square,
    ... )
    >>> adapter = Adapter(transforms=[transform_x, transform_y])
    >>> params_transformed = adapter.transform(params)
    >>> params_inverse = adapter.inverse(params_transformed)
    >>> assert all(params_inverse == params)

    """

    def __init__(self, transforms: ParameterTransform | list[ParameterTransform] | None = None):
        if transforms is None:
            transforms = []
        elif isinstance(transforms, ParameterTransform):
            # ParameterConstraint subclasses ParameterTransform, so this also wraps a single constraint.
            transforms = [transforms]

        self.transforms = list(transforms)

    def __repr__(self) -> str:
        """Create a string representation that shows the transformations."""
        return format_repr(self)

    @property
    def parameter_names(self) -> list[str]:
        """Unique names of parameters used in the transformations."""
        param_names: list[str] = []
        for transform in self.transforms:
            param_names.extend(transform.parameter_names)
            # Only a dynamic bound names a parameter. A static bound is a number, which belongs in no
            # parameter frame and must not be reported as a column a fitter has to supply.
            param_names.extend(
                bound
                for bound in (getattr(transform, "lower", None), getattr(transform, "upper", None))
                if isinstance(bound, str)
            )
        return list(dict.fromkeys(param_names))

    @doc
    def transform(self, parameters: P, dtype: str | None = None) -> P:
        """
        Apply the transformations sequentially.

        Applies each transformation in the list of transforms to the parameters in order.

        Parameters
        ----------
        %(parameters)s
        %(dtype)s

        Returns
        -------
        pd.DataFrame
            Transformed parameters after applying all transformations.

        """
        for transform in self.transforms:
            parameters = transform.transform(parameters, dtype=dtype)

        return parameters

    @doc
    def inverse(self, parameters: P, dtype: str | None = None) -> P:
        """
        Apply the inverse transformations sequentially.

        Applies each inverse transformation in the list of transforms to the parameters in reverse order.

        Parameters
        ----------
        %(parameters)s
        %(dtype)s

        Returns
        -------
        pd.DataFrame
            Transformed parameters after applying all inverse transformations in reverse order.

        """
        for transform in reversed(self.transforms):
            parameters = transform.inverse(parameters, dtype=dtype)

        return parameters
