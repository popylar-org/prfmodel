"""Utility functions."""

import functools
import math
import re
from collections.abc import Callable
from typing import TYPE_CHECKING
from typing import cast
import keras
import numpy as np
import pandas as pd
from keras import ops
from keras.config import floatx
from ._docstring import doc
from .typing import Tensor
from .typing import TensorLike

if TYPE_CHECKING:
    # Imported for typing only: 'prfmodel.stimuli' imports 'get_dtype' from this module at runtime.
    from .stimuli import Stimulus

_EXPECTED_NDIM = 2

DTYPES = {"float16", "float32", "float64"}
"""
Accepted dtypes for `prfmodel.typing.Tensor` objects.

Accepted dtypes are: `"float16"`, `"float32"`, and `"float64"`.

"""


@doc
def convert_parameters_to_tensor(parameters: pd.DataFrame, dtype: str) -> Tensor:
    """Convert model parameters in a dataframe into a tensor.

    Parameters
    ----------
    %(parameters)s

    Returns
    -------
    Tensor
        Tensor with the first axis corresponding to units and the second axis corresponding to different parameters.

    Examples
    --------
    Single parameters:

    >>> import pandas as pd
    >>> params = pd.DataFrame({
    ...     "param_1": [0.0, 1.0, 2.0],
    ... })
    >>> x = convert_parameters_to_tensor(params, dtype="float32")
    >>> print(x.shape)
    (3, 1)

    Multiple parameters:

    >>> params = pd.DataFrame({
    ...     "param_1": [0.0, 1.0, 2.0],
    ...     "param_2": [0.0, -1.0, -2.0],
    ... })
    >>> x = convert_parameters_to_tensor(params, dtype="float32")
    >>> print(x.shape)
    (3, 2)

    """
    return ops.convert_to_tensor(parameters, dtype=dtype)


def get_dtype(dtype: str | None) -> str:
    """Get the (default) dtype.

    Utility function to pass through a dtype or get the default dtype set by :func:`keras.config.floatx()`.

    Parameters
    ----------
    dtype : str or None
        The dtype to pass through. If `None`, returns :func:`keras.config.floatx()`.

    Returns
    -------
    str
        The dtype.

    Raises
    ------
    ValueError
        When `dtype` is not of the values defined in :const:`DTYPES`. Keras' ``bfloat16`` is currently not supported,
        so this also raises when `keras.config.floatx() == 'bfloat16'`.
    ValueError
        When `dtype` is ``float64`` with the JAX backend and JAX's 64-bit mode is not enabled. JAX would then
        silently compute in ``float32``.

    """
    dtype = dtype or floatx()
    if dtype not in DTYPES:
        msg = f"The requested dtype must be one of {DTYPES}"
        raise ValueError(msg)
    if dtype == "float64" and keras.backend.backend() == "jax":
        _check_jax_float64()
    return dtype


def _check_jax_float64() -> None:
    import jax  # noqa: PLC0415 (only installed with the JAX backend)

    # Without 64-bit mode, JAX canonicalizes float64 to float32 instead of raising an error
    if jax.dtypes.canonicalize_dtype(np.float64) != np.float64:
        msg = (
            "dtype 'float64' was requested, but JAX computes in float32 unless 64-bit mode is enabled. Set the "
            "environment variable JAX_ENABLE_X64=true before importing JAX, or call "
            "jax.config.update('jax_enable_x64', True) at startup."
        )
        raise ValueError(msg)


def batched(fn: Callable) -> Callable:
    """Decorate a model prediction function to make batched predictions.

    Splits the `parameters` argument (a :class:`pandas.DataFrame`) along the row (unit) dimension into
    chunks of size `batch_size`, calls `fn` for each chunk, and concatenates the results along the first axis.

    The wrapped function gains a ``batch_size`` keyword argument. When ``batch_size`` is ``None`` (the default),
    all units are processed in a single call.

    Parameters
    ----------
    fn : callable
        A model prediction function with signature ``fn(stimulus, parameters, **kwargs)``.

    Returns
    -------
    callable
        Wrapped function with signature ``fn(stimulus, parameters, *, batch_size=None, **kwargs)``.

    Notes
    -----
    The wrapper preserves the return type of `fn`: batches of :class:`numpy.ndarray` are concatenated with
    :func:`numpy.concatenate` and batches of backend tensors with :func:`keras.ops.concatenate`. A wrapped
    model facade therefore returns a :class:`numpy.ndarray` whether or not `batch_size` is given.

    Examples
    --------
    >>> from prfmodel.utils import batched
    >>> batched_predict = batched(model)  # doctest: +SKIP
    >>> result = batched_predict(stimulus, parameters, batch_size=128)  # doctest: +SKIP

    As a decorator:

    >>> @batched
    ... def predict(stimulus, parameters, *, dtype=None):
    ...     ...
    >>> result = predict(stimulus, parameters, batch_size=64)  # doctest: +SKIP

    """

    @functools.wraps(fn)
    def wrapper(
        stimulus: "Stimulus",
        parameters: pd.DataFrame,
        batch_size: int | None = None,
        **kwargs,
    ) -> Tensor | np.ndarray:
        if batch_size is None:
            return fn(stimulus, parameters, **kwargs)

        num_units = len(parameters)
        num_batches = math.ceil(num_units / batch_size)

        results = []
        for i in range(num_batches):
            start = i * batch_size
            end = min(start + batch_size, num_units)
            batch_parameters = parameters.iloc[start:end]
            results.append(fn(stimulus, batch_parameters, **kwargs))

        # 'ops.concatenate' returns a backend tensor even for array inputs, which would make the return type
        # of a wrapped model facade depend on whether 'batch_size' was given. Concatenate in kind instead.
        if isinstance(results[0], np.ndarray):
            return np.concatenate(results, axis=0)

        return ops.concatenate(results, axis=0)

    return wrapper


def _get_common_shape(data: dict) -> tuple[int, ...]:
    shapes = [ops.convert_to_tensor(val).shape for val in data.values()]
    try:
        return np.broadcast_shapes(*shapes)
    except ValueError as exc:
        # Replace argnums with dict keys in error message
        def _replace_arg(match: re.Match) -> str:
            num = match.group(1)
            return f"arg {list(data.keys())[num]}"

        msg = re.sub(r"arg \d+", _replace_arg, repr(exc))
        raise ValueError(msg) from exc


def _get_norm_fun(norm: str) -> Callable:
    norm_dict = {
        "sum": ops.sum,
        "max": ops.max,
        "mean": ops.mean,
        "norm": ops.norm,
    }

    if norm not in norm_dict:
        msg = f"Argument 'norm' must be in {list(norm_dict.keys())}"
        raise ValueError(msg)

    return norm_dict[norm]


def normalize_response(response: TensorLike, norm: str | None = "sum") -> Tensor:
    """
    Normalize a response.

    Divides a response by a normalization (e.g., its sum) computed over the second dimension.

    Parameters
    ----------
    response : :data:`prfmodel.typing.TensorLike`
        Response with shape (num_units, num_frames).
    norm : str, optional, default="sum"
        Normalization to apply.

    Returns
    -------
    Tensor
        The normalized response with shape (num_units, num_frames).

    Notes
    -----
    Returns a non-finite response when the normalization is zero.

    Examples
    --------
    >>> import numpy as np
    >>> from prfmodel.utils import normalize_response
    >>> response = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    >>> normed = normalize_response(response, norm="sum")
    >>> print(normed.shape)
    (2, 3)
    >>> from keras import ops
    >>> print(round(float(ops.sum(normed[0])), 6))
    1.0

    """
    response = cast("Tensor", ops.convert_to_tensor(response))
    response_ndim = ops.ndim(response)

    if response_ndim != _EXPECTED_NDIM:
        msg = f"Response must have two dimensions but {response_ndim} dimensions were found"
        raise ValueError(msg)

    if norm is None:
        return response

    norm_fun = _get_norm_fun(norm)

    response_norm = norm_fun(response, axis=1, keepdims=True)

    return response / response_norm


@doc
class TensorFrame:
    """
    A dictionary-like object that supports dataframe-style column selection but returns Keras tensors.

    This is the tensor-holding counterpart of the :class:`pandas.DataFrame` that models accept in their
    :meth:`call` implementation. Use :func:`prfmodel.utils.as_tensor_frame` to build one from a data frame.

    Parameters
    ----------
    data : dict
        Dictionary of parameter tensors to perform column style selection on.
    %(dtype)s

    """

    def __init__(self, data: dict, dtype: str | None = None):
        dtype = get_dtype(dtype)

        # Build a new mapping rather than writing back into 'data'. Callers keep owning the dictionary they
        # pass -- the fitters hand in the same parameter mapping on every optimization step -- so mutating
        # the argument would leak tensors reshaped against an earlier call back to the caller.
        reshaped = {key: self._reshape_item(key, ops.convert_to_tensor(val, dtype=dtype)) for key, val in data.items()}

        item_shape = _get_common_shape(reshaped)

        self._data = {key: ops.broadcast_to(val, item_shape) for key, val in reshaped.items()}
        self._item_shape = item_shape
        self._dtype = dtype

    @staticmethod
    def _reshape_item(key: str, value: Tensor) -> Tensor:
        new_value = ops.squeeze(value)
        # We cannot use tensor.ndim() because keras.Variable does not have this attribute
        value_ndim = len(new_value.shape)

        if value_ndim == 0:
            new_value = ops.expand_dims(new_value, 0)
        elif value_ndim > 1:
            msg = f"Data element {key} must be broadcastable to a single dimension but has shape {new_value.shape}"
            raise ValueError(msg)

        return new_value

    def __getitem__(self, key: str | list[str]) -> Tensor:
        if isinstance(key, str):
            return ops.convert_to_tensor(self._data[key], self._dtype)

        return ops.stack([self._data[key] for key in key], axis=1)

    def __setitem__(self, key: str | list[str], value: Tensor | float) -> None:
        # A scalar is accepted so that a caller can fill a whole column with one value, which is how
        # 'BaseImpulse' merges its default parameters.
        item = ops.convert_to_tensor(value, dtype=self._dtype)

        value_ndim = len(item.shape)

        if isinstance(key, str) and (
            value_ndim < _EXPECTED_NDIM or (value_ndim == _EXPECTED_NDIM and item.shape[1] == 1)
        ):
            self._data[key] = ops.broadcast_to(self._reshape_item(key, item), self._item_shape)

        elif isinstance(key, list) and all(isinstance(k, str) for k in key) and value_ndim == _EXPECTED_NDIM:
            transposed = ops.transpose(ops.broadcast_to(item, (self._item_shape[0], len(key))))

            for _key, _val in zip(key, transposed, strict=True):
                self._data[_key] = _val

        else:
            msg = f"Value shape {item.shape} did not match the expected shape {self.shape}"
            raise ValueError(msg)

    @property
    def columns(self) -> list[str]:
        """Names of parameter columns."""
        return list(self._data.keys())

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the parameters (rows, columns)."""
        return (self._item_shape[0], len(self.columns))

    @property
    def dtype(self) -> str:
        """
        The dtype of the parameters.

        If `None`, uses `keras.config.floatx()` which defaults
        to `float32`.
        """
        return self._dtype

    def copy(self) -> "TensorFrame":
        """Create a copy of the object."""
        return TensorFrame(self.to_dict(), dtype=self._dtype)

    def to_dict(self) -> dict:
        """Return the parameter tensors as a plain dictionary keyed by parameter name."""
        return dict(self._data)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert the object into a dataframe.

        The tensors are converted to NumPy arrays first, because pandas cannot read tensors that live on an
        accelerator (e.g., a CUDA or Apple MPS device).

        """
        return pd.DataFrame({key: ops.convert_to_numpy(value) for key, value in self._data.items()})


@doc
def as_tensor_frame(
    parameters: "pd.DataFrame | TensorFrame",
    dtype: str,
) -> TensorFrame:
    """Convert user-supplied parameters into the tensor-holding representation.

    This converts the parameters from a model's user-facing
    :meth:`__call__` to its tensor-only :meth:`call` implementation.

    Parameters
    ----------
    parameters : pandas.DataFrame or TensorFrame
        Parameters to convert. A :class:`~prfmodel.utils.TensorFrame` is returned unchanged when it already
        carries `dtype`, and rebuilt with `dtype` otherwise.
    dtype : str
        The dtype that parameter tensors are converted to.

    Returns
    -------
    %(parameters_tensors)s

    Examples
    --------
    >>> import pandas as pd
    >>> from prfmodel.utils import as_tensor_frame
    >>> params = as_tensor_frame(pd.DataFrame({"sigma": [1.0, 1.5]}), dtype="float32")
    >>> print(params.shape)
    (2, 1)
    >>> as_tensor_frame(params, dtype="float32") is params
    True

    """
    if isinstance(parameters, TensorFrame):
        if parameters.dtype == dtype:
            return parameters

        return TensorFrame(parameters.to_dict(), dtype=dtype)

    return TensorFrame(parameters.to_dict(orient="list"), dtype=dtype)


def calculate_polar_angle(mu_x: np.ndarray | pd.Series, mu_y: np.ndarray | pd.Series) -> np.ndarray:
    r"""Calculate the polar angle of two-dimensional population receptive field (pRF) centers.

    The polar angle runs counterclockwise from the positive x-axis (e.g., the right side of the screen). It lies in
    :math:`[-\pi, \pi]`, where positive angles correspond to the upper and negative angles to the lower half of the
    visual field.

    Parameters
    ----------
    mu_x : numpy.ndarray or pandas.Series
        Horizontal coordinate of the pRF centers.
    mu_y : numpy.ndarray or pandas.Series
        Vertical coordinate of the pRF centers.

    Returns
    -------
    numpy.ndarray
        Polar angle of the pRF centers in radians.

    Notes
    -----
    Angles are cyclic (:math:`-\pi` and :math:`\pi` are the same direction), so they should not be averaged directly.
    To average pRF centers (e.g., when projecting them onto a surface), average `mu_x` and `mu_y` separately and
    calculate the polar angle afterwards.

    Examples
    --------
    >>> import numpy as np
    >>> calculate_polar_angle(np.array([1.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0]))
    array([0.        , 1.57079633, 3.14159265])

    """
    return np.arctan2(np.asarray(mu_y, dtype=float), np.asarray(mu_x, dtype=float))


def calculate_eccentricity(mu_x: np.ndarray | pd.Series, mu_y: np.ndarray | pd.Series) -> np.ndarray:
    """Calculate the eccentricity of two-dimensional population receptive field (pRF) centers.

    The eccentricity is the distance of the pRF center from the origin of the visual field (e.g., the center of the
    screen).

    Parameters
    ----------
    mu_x : numpy.ndarray or pandas.Series
        Horizontal coordinate of the pRF centers.
    mu_y : numpy.ndarray or pandas.Series
        Vertical coordinate of the pRF centers.

    Returns
    -------
    numpy.ndarray
        Eccentricity of the pRF centers in the units of `mu_x` and `mu_y`.

    Examples
    --------
    >>> import numpy as np
    >>> calculate_eccentricity(np.array([3.0, 0.0]), np.array([4.0, -2.0]))
    array([5., 2.])

    """
    return np.hypot(np.asarray(mu_x, dtype=float), np.asarray(mu_y, dtype=float))


def calculate_r_squared(observed: np.ndarray | Tensor, predicted: np.ndarray | Tensor) -> np.ndarray:
    r"""Calculate the coefficient of determination (R-squared) of predicted responses for each unit.

    The R-squared is the proportion of variance in the observed response over time that is explained by the predicted
    response.

    Parameters
    ----------
    observed : numpy.ndarray or :data:`prfmodel.typing.Tensor`
        Observed response with shape `(num_units, num_frames)`.
    predicted : numpy.ndarray or :data:`prfmodel.typing.Tensor`
        Predicted response with the same shape as `observed`.

    Returns
    -------
    numpy.ndarray
        R-squared of each unit with shape `(num_units,)`.

    Raises
    ------
    ValueError
        If `observed` and `predicted` do not have the same shape.

    Notes
    -----
    The R-squared is at most one and can be negative when the prediction is worse than a flat line at the mean of the
    observed response (e.g., when evaluating predictions out-of-sample). It is `NaN` for units with a constant
    observed response, for which the explained variance is undefined. It is calculated as:

    .. math::

        R^2 = 1 - \frac{\sum_t (y_t - \hat{y}_t)^2}{\sum_t (y_t - \bar{y})^2}

    where :math:`y_t` is the observed and :math:`\hat{y}_t` the predicted response at time frame :math:`t`, and
    :math:`\bar{y}` is the mean of the observed response.

    The score is computed over the last axis, so `observed` and `predicted` can also have shape `(num_frames,)` for a
    single unit.

    Examples
    --------
    >>> import numpy as np
    >>> observed = np.array([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]])
    >>> predicted = np.array([[1.0, 2.0, 3.0, 4.0], [2.5, 2.5, 2.5, 2.5]])
    >>> calculate_r_squared(observed, predicted)
    array([1., 0.])

    """
    observed = np.asarray(ops.convert_to_numpy(observed), dtype=float)
    predicted = np.asarray(ops.convert_to_numpy(predicted), dtype=float)

    if observed.shape != predicted.shape:
        msg = (
            f"'observed' and 'predicted' must have the same shape, but have shapes {observed.shape} "
            f"and {predicted.shape}"
        )
        raise ValueError(msg)

    ss_residual = np.sum((observed - predicted) ** 2, axis=-1)
    ss_total = np.sum((observed - np.mean(observed, axis=-1, keepdims=True)) ** 2, axis=-1)

    # The explained variance of a constant observed response is undefined
    return 1.0 - np.divide(ss_residual, ss_total, out=np.full_like(ss_total, np.nan), where=ss_total > 0.0)
