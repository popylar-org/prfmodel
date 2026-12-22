"""Grid fitters."""

import math
import warnings
from collections.abc import Callable
from collections.abc import Mapping
from itertools import chain
from typing import TypeVar
from typing import cast
import keras
import numpy as np
import pandas as pd
from keras import ops
from numpy.typing import ArrayLike
from tqdm.auto import tqdm
from prfmodel._backend import compile_fun
from prfmodel._backend import full_precision_matmul
from prfmodel._docstring import doc
from prfmodel._repr import format_history_repr
from prfmodel._repr import format_repr
from prfmodel.fitters._validation import _find_valid_units
from prfmodel.fitters._validation import _validate_data_shape
from prfmodel.fitters._validation import _validate_parameter_names
from prfmodel.fitters.losses import CorrelationLoss
from prfmodel.models.base import BaseCanonical
from prfmodel.regressors.base import BaseRegressors
from prfmodel.regressors.base import _extract_regressor_design
from prfmodel.regressors.base import _validate_regressors_argument
from prfmodel.stimuli import Stimulus
from prfmodel.typing import Tensor
from prfmodel.utils import TensorFrame
from prfmodel.utils import get_dtype

ParameterKey = TypeVar("ParameterKey", bound=str | tuple[str, ...])
"""Key of the parameter values: a parameter name, or a tuple of names whose values vary together."""


class InfiniteLossWarning(UserWarning):
    """Warning for when infinite loss values are returned."""


def _parameter_axes(
    parameter_values: Mapping[ParameterKey, Tensor | ArrayLike],
) -> tuple[list[str], list[np.ndarray]]:
    """Split the parameter values into the axes of the grid.

    Each key of `parameter_values` becomes one axis: a 2D array of shape `(num_values, num_names)`, whose rows are
    the values that the names of the key take together. A string key is an axis with a single name. The grid is the
    cartesian product of the axes.

    Returns
    -------
    list[str]
        Names of all parameters, in the order of the keys and, within a tuple key, of its names.
    list[numpy.ndarray]
        One array per key, whose columns are the parameters of that key, in the same order as the names.

    """
    parameter_names: list[str] = []
    axes: list[np.ndarray] = []

    for key, values in parameter_values.items():
        array = ops.convert_to_numpy(values)

        if isinstance(key, tuple):
            if len(key) == 0 or array.ndim != 2 or array.shape[1] != len(key):  # noqa: PLR2004 (2D array)
                msg = (
                    f"Values for the parameters {key} must be a 2D array with one column per parameter "
                    f"(shape (num_values, {len(key)})), but have shape {array.shape}"
                )
                raise ValueError(msg)
            names = list(key)
        else:
            # A single value (e.g., 'baseline': 0.0) is a grid axis with one value
            if array.ndim == 0:
                array = array.reshape(1)
            if array.ndim != 1:
                msg = (
                    f"Values for the parameter {key!r} must be one-dimensional, but have shape {array.shape}. "
                    "Use a tuple of parameter names as key for values that vary together."
                )
                raise ValueError(msg)
            names = [key]

        if len(array) == 0:
            msg = f"Values for {key!r} are empty"
            raise ValueError(msg)

        parameter_names.extend(names)
        axes.append(array.reshape(len(array), len(names)))

    duplicates = sorted({name for name in parameter_names if parameter_names.count(name) > 1})

    if duplicates:
        msg = f"Argument 'parameter_values' contains parameters in more than one key: {', '.join(duplicates)}"
        raise ValueError(msg)

    return parameter_names, axes


class GridHistory:
    """Grid search metric history.

    Logs losses and metrics over data batches resulting from a grid search.

    Attributes
    ----------
    history : dict
        Dictionary with keys indicating metric names and values containing metric values for each data batch.

    """

    def __init__(self, history: dict[str, np.ndarray]):
        self.history = history

    def __repr__(self) -> str:
        """Create a string representation that shows the metric names and the shapes of their values."""
        return format_history_repr(self, history=self.history)


@doc
class GridFitter:
    """Fit population receptive field models with grid search.

    Estimates model parameters by evaluating the model on a grid of parameter combinations and finding the
    minimum loss.

    Parameters
    ----------
    %(model_fitter)s
    %(stimulus)s
    loss : keras.losses.Loss or Callable, optional
        Loss instance or function with the signature `f(y_true, y_pred)`, where `y_true` is the target data and
        `y_pred` are the model predictions. Default is `None` where a
        :class:`~prfmodel.fitters.losses.CorrelationLoss` loss with `pairwise=True` is used. Note that, when a
        :class:`keras.losses.Loss` instance is used, the argument `reduction` must be set to `"none"` to enable
        loss computation for all data batches. When a function is used, it must return a loss value for every unit in
        `y_true` and `y_pred`. When passing a :class:`~prfmodel.fitters.losses.CorrelationLoss` explicitly, set
        `pairwise=True` as well: the result is the same, but it needs much less memory. The default loss computes in
        `dtype`, whereas a :class:`keras.losses.Loss` instance computes in its own `dtype` (by default
        :func:`keras.config.floatx`), so pass the same `dtype` to it to search with float64 precision.
    compile_step : bool, default=False
        Whether to compile the evaluation of each grid batch with the backend's native primitive: `jax.jit` on JAX,
        `tf.function` on TensorFlow and `torch.compile` on PyTorch. With `False` (the default) the evaluation
        runs eagerly, which is slower but makes it inspectable and produces Python
        tracebacks that point at the offending line. Whether compiling pays off depends on the backend
        and on the problem size.
    %(dtype)s

    Warns
    -----
    %(warns_resolution_mismatch)s

    Notes
    -----
    Depending on the size of the parameter grid and the number of batches in the data, the search can be very
    memory-intensive. For this reason, the grid is first split into batches that are evaluated iteratively.

    When `compile_step` is enabled, the batch evaluation is compiled once and reused for every batch. When the
    grid size is not a multiple of `batch_size` the final batch is smaller and is traced a second time.

    The default :class:`~prfmodel.fitters.losses.CorrelationLoss` is invariant to the baseline and amplitude of the
    prediction, so the target data does not need to be demeaned or converted to percent signal change beforehand.
    The flip side is that parameters which only shift or scale the prediction (typically `baseline` and `amplitude`)
    are not identifiable: all their grid values yield the same loss, and the returned estimate is an arbitrary one
    among them. Fix such parameters to a single placeholder value in the grid and estimate them afterwards with
    :class:`~prfmodel.fitters.LeastSquaresFitter`, or pass a loss that is sensitive to scale (e.g.,
    :class:`keras.losses.MeanSquaredError`) if they must be estimated by the grid search itself.

    Examples
    --------
    Fit a 2D Gaussian population receptive field model.

    >>> import numpy as np
    >>> from prfmodel.examples import load_2d_prf_bar_stimulus
    >>> from prfmodel.models.prf import Gaussian2DPRFModel
    >>> stimulus = load_2d_prf_bar_stimulus()
    >>> # Only fit response model
    >>> model = Gaussian2DPRFModel(
    ...     impulse_model=None,
    ...     scaling_model=None,
    ... )
    >>> fitter = GridFitter(model=model, stimulus=stimulus)
    >>> # Create dummy data for a single unit
    >>> data = np.random.default_rng(0).standard_normal((1, stimulus.design.shape[0]))
    >>> # Define possible parameters in grid
    >>> param_values = {"mu_y": [0.0], "mu_x": [0.0], "sigma": [1.0]}
    >>> # Fit model parameters
    >>> history, params_grid = fitter.fit(data, param_values)
    >>> print(list(params_grid.columns))
    ['mu_y', 'mu_x', 'sigma']
    >>> print(params_grid.shape)
    (1, 3)

    """

    @doc
    def __init__(
        self,
        model: BaseCanonical,
        stimulus: Stimulus,
        loss: keras.losses.Loss | Callable | None = None,
        compile_step: bool = False,
        dtype: str | None = None,
    ):
        self.model = model
        self.stimulus = stimulus

        self.model.check_stimulus(self.stimulus)

        self.dtype = dtype

        if loss is None:
            # Without a dtype, a Keras loss converts its inputs to `keras.config.floatx()`, which would compute the
            # loss of a float64 search in float32
            loss = CorrelationLoss(pairwise=True, reduction="none", dtype=self.dtype)

        self.loss = loss
        self.compile_step = compile_step

    def __repr__(self) -> str:
        """Create a string representation of the fitter that shows its constructor arguments."""
        return format_repr(self)

    @property
    def dtype(self) -> str:
        """The dtype that is used during fitting."""
        return self._dtype

    @dtype.setter
    def dtype(self, value: str | None) -> None:
        self._dtype = get_dtype(value)

    @doc
    def fit(
        self,
        data: Tensor | np.ndarray,
        parameter_values: Mapping[ParameterKey, Tensor | ArrayLike],
        batch_size: int | None = None,
        regressors: pd.DataFrame | None = None,
    ) -> tuple[GridHistory, pd.DataFrame]:
        """
        Fit a population receptive field model to target data.

        Parameters
        ----------
        data : :data:`prfmodel.typing.Tensor` or :class:`numpy.ndarray`
            Target data to fit the model to. Must have shape `(num_units, num_frames)`, where `num_units` is the
            number of units for which parameters are estimated and `num_frames` is the number of time steps.
        parameter_values : Mapping
            Dictionary with keys indicating model parameters and values indicating parameter values in the grid. The
            grid is constructed by taking all combinations of parameters values (i.e., the cartesian product).
            A single value (e.g., ``{"baseline": 0.0}``) is the same as a list with one value.
            A key can also be a tuple of parameter names, whose values vary together: its value is a 2D array of
            shape `(num_values, num_names)` with one column per name, and each row is one candidate. For example,
            ``{("mu_x", "mu_y"): points, "sigma": sigmas}`` evaluates every row of `points` with every value of
            `sigmas`, instead of every combination of the `mu_x` and `mu_y` values.
        batch_size : int, optional
            Number of parameter combinations to evaluate at the same time. If `None` (the default), all combinations
            are evaluated at once.
        regressors : pandas.DataFrame, optional
            Runtime regressor design data forwarded to every model prediction call. Must be provided when the model
            has a ``regressors_model`` configured.

        Returns
        -------
        GridHistory
            A history object that contains loss and metric values for each data batch.
        pandas.DataFrame
            A dataframe with final model parameters. All parameters are NaN for units that are excluded from the
            fit (see Warns).

        Raises
        ------
        ShapeError
            If `data` does not have two dimensions or if its number of columns does not match the number of frames
            in the model prediction.
        ValueError
            If a key of `parameter_values` is not a parameter of the model, a parameter appears in more than one key,
            the values of a key are empty, or they do not have one column per name of a tuple key (one dimension for
            a string key).

        Warns
        -----
        %(warns_invalid_units)s

        """
        data = cast("Tensor", ops.convert_to_tensor(data, dtype=self.dtype))

        parameter_names, axes = _parameter_axes(parameter_values)
        total_grid_size = math.prod(len(axis) for axis in axes)

        _validate_regressors_argument(self.model.models.get("regressors_model"), regressors)
        grid = self._validate_grid(parameter_names, axes)

        # One prediction for a single grid combination before the loop, so that data with the wrong number of
        # frames is reported here rather than as a broadcasting error from inside the loss.
        prediction = self.model(self.stimulus, grid.iloc[:1], regressors=regressors, dtype=self.dtype)
        _validate_data_shape(data, num_frames=prediction.shape[1])

        valid_units = _find_valid_units(data)

        if batch_size is None:
            batch_size = total_grid_size

        best_params = np.full((len(parameter_names), data.shape[0]), fill_value=np.nan, dtype=self.dtype)
        best_loss = np.full((data.shape[0],), fill_value=np.nan, dtype=self.dtype)

        if len(valid_units) > 0:
            best_params[:, valid_units], best_loss[valid_units] = self._search_grid(
                ops.take(data, valid_units, axis=0),
                axes,
                parameter_names,
                batch_size,
                regressors,
            )

        best_params_df = pd.DataFrame(best_params.T, columns=parameter_names)
        return GridHistory({"loss": best_loss}), best_params_df

    def _search_grid(
        self,
        data: Tensor,
        axes: list[np.ndarray],
        parameter_names: list[str],
        batch_size: int,
        regressors: pd.DataFrame | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Find the best parameter combination in the grid for each unit in `data`."""
        grid_shape = tuple(len(axis) for axis in axes)
        total_grid_size = math.prod(grid_shape)

        best_params = np.full((len(parameter_names), data.shape[0]), fill_value=np.nan, dtype=self.dtype)
        best_loss = np.full((data.shape[0],), fill_value=np.inf, dtype=self.dtype)
        data = ops.expand_dims(data, 0)

        batch_starts = range(0, total_grid_size, batch_size)
        num_batches = len(batch_starts)

        # Full float32 precision for every matrix product in the search, so that reduced TF32 precision on
        # recent GPUs cannot change which grid candidate wins. The evaluation function is built and first
        # called inside the context, which on JAX is where it is traced and where the setting takes effect.
        with full_precision_matmul():
            # Built once and reused for every batch, so the cost of tracing is paid once rather than
            # 'num_batches' times. The data and the regressors are the same on every batch, so they are
            # captured here instead of being passed per batch, which leaves the parameter tensors as the only
            # argument: a 'pandas.DataFrame' is not a valid argument to a compiled function.
            evaluate = self._make_evaluate_fun(data, regressors)

            with tqdm(batch_starts, desc="Processing parameter grid", total=num_batches) as pbar:
                for start in pbar:
                    # The flat indices of the combinations in the batch, split into one row index per axis. They
                    # run in the same order as 'itertools.product' over the axes, the last axis changing fastest.
                    flat_indices = np.arange(start, min(start + batch_size, total_grid_size))
                    axis_indices = np.unravel_index(flat_indices, grid_shape)
                    params = np.concatenate(
                        [axis[indices] for axis, indices in zip(axes, axis_indices, strict=True)],
                        axis=1,
                    ).T
                    self._evaluate_parameter_batch(evaluate, params, parameter_names, best_params, best_loss)
                    pbar.set_postfix({"loss": float(best_loss.mean())})

        if not all(ops.isfinite(best_loss)):
            msg = "Non-finite loss values and NaN parameter estimates returned for some data batches"
            warnings.warn(msg, category=InfiniteLossWarning)

        return best_params, best_loss

    def _validate_grid(
        self,
        parameter_names: list[str],
        axes: list[np.ndarray],
    ) -> pd.DataFrame:
        # The batches are evaluated through 'call', which must stay traceable and so validates nothing. These
        # are the checks the public model facade would have run, before the loop. The grid is a
        # cartesian product and every domain check is elementwise on a single parameter, so checking each axis
        # once covers every combination the loop will evaluate. Each axis is tiled to a common length rather
        # than expanded into the product, which keeps this proportional to the longest axis. The rows of an axis
        # are tiled whole, so that the values of a tuple key stay together.
        #
        # An extra name would multiply the size of the grid without changing any prediction, and a misspelled
        # name for a parameter with a default would pass the check for missing names, so both raise here.
        _validate_parameter_names(parameter_names, self.model.parameter_names, "parameter_values")

        rows = np.arange(max((len(axis) for axis in axes), default=0))
        # Column by column, so that each parameter keeps the dtype of its values
        columns = chain.from_iterable(axis[rows % len(axis)].T for axis in axes)
        grid = pd.DataFrame(dict(zip(parameter_names, columns, strict=True)))

        self.model.check_parameter_names(grid)
        self.model.check_parameter_values(grid)

        return grid

    def _make_evaluate_fun(self, data: Tensor, regressors: pd.DataFrame | None) -> Callable:
        stimulus = self.stimulus.to_tensors(self.dtype)
        regressors_model = cast("BaseRegressors | None", self.model.models.get("regressors_model"))
        regressors_consumed = _extract_regressor_design(regressors_model, regressors, self.dtype)

        def evaluate(param_tensors: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
            params = TensorFrame(param_tensors, dtype=self.dtype)
            pred = ops.expand_dims(self.model.call(stimulus, params, regressors=regressors_consumed), 1)
            losses = self.loss(data, pred)

            return ops.amin(losses, axis=0), ops.argmin(losses, axis=0)

        return compile_fun(evaluate) if self.compile_step else evaluate

    def _evaluate_parameter_batch(
        self,
        evaluate: Callable,
        params: np.ndarray,
        parameter_names: list[str],
        best_params: np.ndarray,
        best_loss: np.ndarray,
    ) -> None:
        """Evaluate a batch of parameter combinations and update best parameters if improved.

        `params` has shape `(num_params, batch_size)`, with one row per name in `parameter_names`.
        """
        param_tensors = {
            name: ops.convert_to_tensor(values, dtype=self.dtype)
            for name, values in zip(parameter_names, params, strict=True)
        }

        min_loss, min_loss_idx = evaluate(param_tensors)

        min_loss = ops.convert_to_numpy(min_loss)
        min_loss_idx = ops.convert_to_numpy(min_loss_idx)
        is_better = min_loss < best_loss
        best_loss[is_better] = min_loss[is_better]
        best_params[:, is_better] = params[:, min_loss_idx[is_better]]
