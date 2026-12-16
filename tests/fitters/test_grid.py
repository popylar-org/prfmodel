"""Tests for grid fitting."""

import warnings
from itertools import product
import keras
import numpy as np
import pandas as pd
import pytest
from keras import ops
from prfmodel.exceptions import InvalidUnitsWarning
from prfmodel.exceptions import ShapeError
from prfmodel.fitters import GridFitter
from prfmodel.fitters import GridHistory
from prfmodel.fitters import grid_values_prf_points
from prfmodel.fitters._grid import InfiniteLossWarning
from prfmodel.fitters.losses import CorrelationLoss
from prfmodel.models.prf import Gaussian2DPRFModel
from prfmodel.regressors import AdditiveRegressors
from prfmodel.stimuli import PRFStimulus
from prfmodel.typing import Tensor
from tests.conftest import TestSetup
from tests.conftest import parametrize_impulse_model
from tests.conftest import xfail_torch_float64
from tests.reference import _oracle
from .conftest import INVALID_UNITS_MESSAGE
from .conftest import insert_invalid_units
from .conftest import parametrize_dtype


def _param_ranges() -> dict[str, list]:
    """Parameter ranges shared by the grid search test classes.

    The data-generating parameters need to be included in the grid for the grid search to exactly recover them.

    """
    return {
        "mu_x": list(range(-2, 3, 1)),
        "mu_y": list(range(-2, 3, 1)),
        "sigma": list(range(1, 4, 1)),
        "delay": [6.0],
        "dispersion": [0.9],
        "undershoot": [12.0],
        "u_dispersion": [0.9],
        "ratio": [0.48],
        "weight_deriv": [0.5],
        "baseline": [0.1, -0.1, 0.5],
        "amplitude": [-2.0, 1.2, 0.1],
    }


class TestGridFitter(TestSetup):
    """Tests for GridFitter class."""

    def _check_history(self, history: GridHistory) -> None:
        assert isinstance(history, GridHistory)
        assert isinstance(history.history, dict)
        assert isinstance(history.history["loss"], np.ndarray)

    def _check_grid_params(self, result_params: pd.DataFrame, params: pd.DataFrame, check_params: list[str]) -> None:
        assert isinstance(result_params, pd.DataFrame)
        assert result_params.shape == params.shape
        assert np.allclose(result_params[check_params], params[check_params], equal_nan=True)

    @pytest.fixture
    def param_ranges(self):
        """Parameter ranges."""
        return _param_ranges()

    @parametrize_dtype
    @parametrize_impulse_model
    @pytest.mark.parametrize(
        ("loss", "check_params"),
        [
            # Correlation loss ignores differences in baseline and amplitude. The default computes it with a
            # matrix product ('pairwise=True'), the explicit instance by broadcasting.
            (None, ["mu_x", "mu_y", "sigma"]),
            (CorrelationLoss(reduction="none"), ["mu_x", "mu_y", "sigma"]),
            # MSE is sensitive to baseline and amplitude
            (keras.losses.MeanSquaredError(reduction="none"), ["mu_x", "mu_y", "sigma", "baseline", "amplitude"]),
        ],
    )
    def test_fit(  # noqa: PLR0913 (too many arguments in function definition)
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        loss: keras.losses.Loss,
        params: pd.DataFrame,
        param_ranges: dict[str, np.ndarray],
        check_params: list[str],
        dtype: str,
    ):
        """Test that the grid search recovers the parameters an independent model generated data from.

        The target comes from `tests.reference._oracle`, a plain NumPy/SciPy implementation of the
        forward pipeline, rather than from `model` itself. Generating it with `model` would make the
        recovery circular: any error in the forward model would appear in both the data and the
        search, cancel exactly, and leave the true parameters at the optimum regardless.

        A grid search is the most forgiving place to do this, because its output is discrete -- small
        numerical differences between the two implementations cannot move the result off the correct
        grid point.

        """
        fitter = GridFitter(
            model=model,
            stimulus=stimulus,
            loss=loss,
            dtype=dtype,
        )

        observed = _oracle.predict(stimulus, params, frames=_oracle.impulse_frames())

        history, grid_params = fitter.fit(observed, param_ranges, batch_size=20)

        self._check_history(history)
        self._check_grid_params(grid_params, params, check_params)

    def test_fit_default_loss_is_offset_invariant(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        params: pd.DataFrame,
        param_ranges: dict[str, np.ndarray],
    ):
        """Test that the default loss recovers the pRF from data with a baseline that is absent from the grid."""
        fitter = GridFitter(
            model=model,
            stimulus=stimulus,
        )

        shifted_params = params.copy()
        shifted_params["baseline"] += 10.0
        observed = model(stimulus, shifted_params)

        # The data baseline is far outside the grid, which only offers baselines close to zero
        offset_ranges = {**param_ranges, "baseline": [0.0]}

        history, grid_params = fitter.fit(observed, offset_ranges, batch_size=20)

        self._check_history(history)
        self._check_grid_params(grid_params, params, ["mu_x", "mu_y", "sigma"])

    def test_default_loss_is_pairwise(self, stimulus: PRFStimulus, model: Gaussian2DPRFModel):
        """Test that the default loss compares every grid candidate with every unit as a matrix product."""
        fitter = GridFitter(model=model, stimulus=stimulus)

        assert type(fitter.loss) is CorrelationLoss
        assert fitter.loss.pairwise

    @parametrize_dtype
    def test_default_loss_uses_the_fitter_dtype(self, stimulus: PRFStimulus, model: Gaussian2DPRFModel, dtype: str):
        """Test that the default loss computes in the dtype of the fitter, not in `keras.config.floatx()`."""
        fitter = GridFitter(model=model, stimulus=stimulus, dtype=dtype)

        assert fitter.loss.dtype == fitter.dtype

    @pytest.mark.parametrize(
        ("dtype", "atol"),
        [
            (None, 1e-5),
            ("float32", 1e-5),
            # A float32 loss gives errors of ~1e-7, so this tolerance detects a float64 search with a float32 loss
            pytest.param("float64", 1e-12, marks=xfail_torch_float64),
        ],
    )
    def test_pairwise_and_broadcast_searches_agree(  # noqa: PLR0913 (too many arguments in function definition)
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        params: pd.DataFrame,
        param_ranges: dict[str, np.ndarray],
        dtype: str | None,
        atol: float,
    ):
        """Test that the matrix product and broadcasting find the same pRF with the same loss.

        Only the pRF parameters are compared. `baseline` and `amplitude` are not identifiable under the
        correlation loss, so which of their grid values wins is an arbitrary tie-break.

        The explicit loss gets the same dtype as the fitter, because a Keras loss computes in
        `keras.config.floatx()` otherwise. On the torch backend, the matrix product computes in float32
        (see `xfail_torch_float64`), so the float64 search is expected to fail there.

        """
        observed = _oracle.predict(stimulus, params, frames=_oracle.impulse_frames())

        history_pairwise, params_pairwise = GridFitter(model=model, stimulus=stimulus, dtype=dtype).fit(
            observed,
            param_ranges,
            batch_size=20,
        )
        history_broadcast, params_broadcast = GridFitter(
            model=model,
            stimulus=stimulus,
            loss=CorrelationLoss(reduction="none", dtype=dtype),
            dtype=dtype,
        ).fit(observed, param_ranges, batch_size=20)

        prf_params = ["mu_x", "mu_y", "sigma"]
        pd.testing.assert_frame_equal(params_pairwise[prf_params], params_broadcast[prf_params])
        np.testing.assert_allclose(
            history_pairwise.history["loss"],
            history_broadcast.history["loss"],
            rtol=0.0,
            atol=atol,
        )

    def test_fit_infinite_loss_warning(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        params: pd.DataFrame,
        param_ranges: dict[str, np.ndarray],
    ):
        """Test that fit returns an infinite loss warning and matching NaN estimates when appropriate."""

        def infinite_loss(y_true: Tensor, y_pred: Tensor) -> Tensor:
            return ops.sum(ops.square(y_true - y_pred), axis=-1) + np.inf

        fitter = GridFitter(
            model=model,
            stimulus=stimulus,
            loss=infinite_loss,
        )

        observed = ops.convert_to_numpy(model(stimulus, params))

        with pytest.warns(InfiniteLossWarning):
            history, grid_params = fitter.fit(observed, param_ranges, batch_size=20)

        self._check_history(history)
        assert np.all(np.isposinf(history.history["loss"]))
        assert grid_params.shape == (len(params), len(param_ranges))
        assert grid_params.isna().all().all()


class TestGridFitterInvalidUnits(TestSetup):
    """Tests that units with a constant or non-finite time series are excluded from the search."""

    @pytest.fixture
    def param_ranges(self):
        """Parameter ranges."""
        return _param_ranges()

    def test_invalid_units_are_excluded(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        params: pd.DataFrame,
        param_ranges: dict[str, list],
    ):
        """Excluded units get NaN parameters and losses, and the other units get what they get on their own."""
        observed = ops.convert_to_numpy(model(stimulus, params))
        data, is_valid = insert_invalid_units(observed)
        fitter = GridFitter(model=model, stimulus=stimulus)

        with pytest.warns(InvalidUnitsWarning, match=INVALID_UNITS_MESSAGE):
            history, grid_params = fitter.fit(data, param_ranges, batch_size=100)

        expected_history, expected_params = fitter.fit(observed, param_ranges, batch_size=100)

        assert grid_params.shape == (len(data), len(param_ranges))
        assert grid_params[~is_valid].isna().all().all()
        assert np.all(np.isnan(history.history["loss"][~is_valid]))
        pd.testing.assert_frame_equal(grid_params[is_valid].reset_index(drop=True), expected_params)
        np.testing.assert_array_equal(history.history["loss"][is_valid], expected_history.history["loss"])

    def test_all_units_excluded(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        param_ranges: dict[str, list],
    ):
        """Data in which no unit can be fit returns NaN for every unit instead of raising."""
        data = np.zeros((3, stimulus.design.shape[0]))

        with pytest.warns(InvalidUnitsWarning, match="Excluded 3 of 3 units"):
            history, grid_params = GridFitter(model=model, stimulus=stimulus).fit(data, param_ranges)

        assert grid_params.shape == (len(data), len(param_ranges))
        assert grid_params.isna().all().all()
        assert np.all(np.isnan(history.history["loss"]))

    def test_valid_units_do_not_warn(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        params: pd.DataFrame,
        param_ranges: dict[str, list],
    ):
        """Data in which every unit can be fit does not warn."""
        observed = ops.convert_to_numpy(model(stimulus, params))

        with warnings.catch_warnings():
            warnings.simplefilter("error", InvalidUnitsWarning)
            GridFitter(model=model, stimulus=stimulus).fit(observed, param_ranges, batch_size=100)


class TestGridFitterValidation(TestSetup):
    """Tests that the grid is validated before the search runs.

    A batch is evaluated through :meth:`~prfmodel.models.base.BaseCanonical.call`, which stays traceable
    and therefore validates nothing. The checks the public facade would have run are done before the
    loop instead, so they have to be asserted here rather than relying on the model to raise.

    """

    @pytest.fixture
    def param_ranges(self):
        """Parameter ranges."""
        return _param_ranges()

    @pytest.fixture
    def observed(self, stimulus: PRFStimulus):
        """Target data of the right shape.

        The values are irrelevant: every test in this class asserts the search raises before any
        combination is evaluated.

        """
        return np.zeros((3, stimulus.design.shape[0]))

    @pytest.mark.parametrize(
        "delay_range",
        [
            # The offending value sits on an axis shorter than the longest one, so it is only reached if
            # the axis is tiled out rather than truncated, and in either position within that axis.
            [-1.0, 6.0],
            [6.0, -1.0],
            [0.0],
        ],
    )
    def test_out_of_domain_parameter_raises(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        param_ranges: dict[str, np.ndarray],
        observed: np.ndarray,
        delay_range: list[float],
    ):
        """Test that a grid sweeping a parameter outside the model domain raises rather than scoring it.

        A non-positive `delay` leaves the gamma density undefined. Evaluated through `call` it yields a
        finite but meaningless value that is free to win the `argmin`, so it has to be rejected up front.

        """
        fitter = GridFitter(model=model, stimulus=stimulus)

        with pytest.raises(ValueError, match="must be > 0"):
            fitter.fit(observed, {**param_ranges, "delay": delay_range})

    def test_out_of_domain_value_on_the_longest_axis_raises(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        param_ranges: dict[str, np.ndarray],
        observed: np.ndarray,
    ):
        """Test that the offending value is still found when its axis is the one every other is tiled to."""
        fitter = GridFitter(model=model, stimulus=stimulus)
        longest = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -1.0]

        with pytest.raises(ValueError, match="must be > 0"):
            fitter.fit(observed, {**param_ranges, "delay": longest})

    def test_missing_parameter_raises(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        param_ranges: dict[str, np.ndarray],
        observed: np.ndarray,
    ):
        """Test that a grid that omits a required parameter names it instead of failing on a lookup."""
        fitter = GridFitter(model=model, stimulus=stimulus)
        incomplete = {name: values for name, values in param_ranges.items() if name != "sigma"}

        with pytest.raises(ValueError, match=r"Missing required parameter names.*sigma"):
            fitter.fit(observed, incomplete)

    def test_regressors_without_a_regressors_model_raises(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        param_ranges: dict[str, np.ndarray],
        observed: np.ndarray,
    ):
        """Test that regressors supplied to a model without a regressors model raise rather than being ignored."""
        fitter = GridFitter(model=model, stimulus=stimulus)
        design = pd.DataFrame({"reg": np.zeros(stimulus.design.shape[0])})

        with pytest.raises(ValueError, match="regressors_model"):
            fitter.fit(observed, param_ranges, regressors=design)

    @pytest.mark.parametrize("ndim", [1, 3])
    def test_data_without_two_dimensions_raises(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        param_ranges: dict[str, np.ndarray],
        observed: np.ndarray,
        ndim: int,
    ):
        """Test that data that is not `(num_units, num_frames)` raises rather than treating frames as units."""
        fitter = GridFitter(model=model, stimulus=stimulus)
        data = observed[0] if ndim == 1 else observed[..., np.newaxis]

        with pytest.raises(ShapeError, match="must have exactly 2 dimensions"):
            fitter.fit(data, param_ranges)

    def test_data_with_wrong_number_of_frames_raises(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        param_ranges: dict[str, np.ndarray],
        observed: np.ndarray,
    ):
        """Test that data whose frames do not match the model prediction raises before the search."""
        fitter = GridFitter(model=model, stimulus=stimulus)
        num_frames = stimulus.design.shape[0]

        with pytest.raises(ShapeError, match=f"must have {num_frames} columns"):
            fitter.fit(observed[:, :-1], param_ranges)

    @pytest.mark.parametrize(
        ("name", "message"),
        [
            # A misspelled parameter with a default would pass the check for missing names
            ("weight_derive", r"'weight_derive' \(did you mean 'weight_deriv'\?\)"),
            ("roi", r"unknown parameter names: 'roi'"),
        ],
    )
    def test_unknown_parameter_name_raises(  # noqa: PLR0913 (too many arguments in function definition)
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        param_ranges: dict[str, list],
        observed: np.ndarray,
        name: str,
        message: str,
    ):
        """Test that a key that is not a model parameter raises rather than being returned as an estimate."""
        fitter = GridFitter(model=model, stimulus=stimulus)

        with pytest.raises(ValueError, match=message):
            fitter.fit(observed, param_ranges | {name: [0.5]})

    def test_valid_grid_does_not_raise(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        params: pd.DataFrame,
        param_ranges: dict[str, np.ndarray],
    ):
        """Test that the validation lets a grid the model is defined on through unchanged."""
        fitter = GridFitter(model=model, stimulus=stimulus)

        history, grid_params = fitter.fit(model(stimulus, params), param_ranges, batch_size=20)

        assert np.isfinite(history.history["loss"]).all()
        assert grid_params.shape == params.shape


class TestGridFitterCompiledStep(TestSetup):
    """Tests for compiling the evaluation of a parameter batch.

    Compiling changes how a batch is evaluated but must not change which parameter combination wins.
    The batch also has to stay traceable: any Python-level branch on a tensor value, or any tensor cached
    across calls, raises once the evaluation is compiled but not while it runs eagerly.

    """

    @pytest.fixture
    def param_ranges(self):
        """Parameter ranges."""
        return _param_ranges()

    def test_the_batch_is_evaluated_eagerly_by_default(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
    ):
        """Test that compilation is never switched on for the caller.

        Unlike an optimization step, a parameter batch is evaluated once, so the trace is not amortized and
        whether compiling is faster depends on the grid size. That is not something the fitter can know.

        """
        fitter = GridFitter(model=model, stimulus=stimulus)

        assert not fitter.compile_step

    def test_compilation_can_be_switched_on(self, stimulus: PRFStimulus, model: Gaussian2DPRFModel):
        """Test that every backend has a compilation primitive available."""
        assert GridFitter(model=model, stimulus=stimulus, compile_step=True).compile_step

    @pytest.mark.parametrize("batch_size", [20, 7])
    def test_compiled_and_eager_searches_agree(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        params: pd.DataFrame,
        param_ranges: dict[str, np.ndarray],
        batch_size: int,
    ):
        """Test that compiling the batch does not change the combination the search arrives at.

        A `batch_size` that does not divide the grid size leaves a smaller final batch, which is traced a
        second time. That second trace is the case in which a tensor cached during the first one would
        surface, so it is exercised alongside the evenly divided case.

        A mean squared error loss is used rather than the default
        :class:`~prfmodel.fitters.losses.CorrelationLoss`, which leaves `baseline` and `amplitude`
        non-identifiable: every one of their grid values then yields the same loss, and which one wins is
        an arbitrary tie-break that float reassociation is free to decide differently.

        """
        observed = model(stimulus, params)
        loss = keras.losses.MeanSquaredError(reduction="none")

        _, compiled = GridFitter(model=model, stimulus=stimulus, loss=loss, compile_step=True).fit(
            observed,
            param_ranges,
            batch_size=batch_size,
        )
        _, eager = GridFitter(model=model, stimulus=stimulus, loss=loss, compile_step=False).fit(
            observed,
            param_ranges,
            batch_size=batch_size,
        )

        pd.testing.assert_frame_equal(compiled, eager)

    @pytest.mark.parametrize("batch_size", [20, 7])
    def test_compiled_and_eager_searches_agree_with_default_loss(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        params: pd.DataFrame,
        param_ranges: dict[str, np.ndarray],
        batch_size: int,
    ):
        """Test that compiling does not change the result of the default loss, which uses a matrix product.

        `baseline` and `amplitude` are fixed to a single value each, since the correlation loss cannot tell
        their grid values apart and would otherwise leave the winner to an arbitrary tie-break.

        """
        observed = model(stimulus, params)
        fixed_ranges = {**param_ranges, "baseline": [0.1], "amplitude": [1.2]}

        history_compiled, compiled = GridFitter(model=model, stimulus=stimulus, compile_step=True).fit(
            observed,
            fixed_ranges,
            batch_size=batch_size,
        )
        history_eager, eager = GridFitter(model=model, stimulus=stimulus, compile_step=False).fit(
            observed,
            fixed_ranges,
            batch_size=batch_size,
        )

        pd.testing.assert_frame_equal(compiled, eager)
        np.testing.assert_allclose(history_compiled.history["loss"], history_eager.history["loss"], atol=1e-6)

    def test_ragged_final_batch_recovers_the_data_generating_parameters(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        params: pd.DataFrame,
        param_ranges: dict[str, np.ndarray],
    ):
        """Test that a smaller final batch does not let a stale trace win the search.

        The final batch is not padded, because a padded combination could win the `argmin` and be
        returned as the estimate. This asserts the true parameters are still recovered exactly.

        """
        fitter = GridFitter(model=model, stimulus=stimulus, compile_step=True)

        _, grid_params = fitter.fit(model(stimulus, params), param_ranges, batch_size=7)

        check_params = ["mu_x", "mu_y", "sigma"]
        assert np.allclose(grid_params[check_params], params[check_params])


class TestGridFitterIgnoresExtraColumns(TestSetup):
    """Tests that a frame column no model reads passes through the fitter untouched."""

    def test_ignores_extra_design_columns(
        self,
        stimulus: PRFStimulus,
        params: pd.DataFrame,
    ):
        """A design column outside the regressor names does not have to be numeric."""
        model = Gaussian2DPRFModel(regressors_model=AdditiveRegressors(names=["mx"]))
        num_frames = stimulus.design.shape[0]
        design = pd.DataFrame({"mx": np.zeros(num_frames), "trial_type": ["rest"] * num_frames})

        grid = {name: np.array([float(params[name].iloc[0])]) for name in params.columns}
        grid["beta_mx"] = np.array([1.0])

        # Not constant, so that the units are searched rather than excluded before the design is used
        observed = ops.convert_to_numpy(model(stimulus, params.assign(beta_mx=1.0), regressors=design))
        _, grid_params = GridFitter(model=model, stimulus=stimulus).fit(observed, grid, regressors=design)

        assert grid_params.shape == (len(params), len(grid))


def _without(param_ranges: dict, *names: str) -> dict:
    """Return the parameter ranges without the given parameters."""
    return {name: values for name, values in param_ranges.items() if name not in names}


class TestGridFitterJointParameters(TestSetup):
    """Tests for parameters that vary together, given as a tuple key of `parameter_values`.

    The values of a tuple key are a 2D array with one row per candidate. Its rows are crossed with the values of the
    other keys, but the parameters within the key are not crossed with each other.

    """

    @pytest.fixture
    def param_ranges(self):
        """Parameter ranges."""
        return _param_ranges()

    @pytest.fixture
    def points(self):
        """Irregular pRF centers `(mu_x, mu_y)` that include the centers of `params` and some that do not."""
        return np.array(
            [
                [0.37, -2.4],
                [-1.0, 1.0],
                [2.2, 1.3],
                [1.0, -1.0],
                [-0.6, -0.8],
                [0.0, 0.0],
            ],
        )

    @pytest.fixture
    def observed(self, stimulus: PRFStimulus):
        """Target data for the tests that raise before any combination is evaluated."""
        return np.zeros((3, stimulus.design.shape[0]))

    def test_joint_axis_matches_cartesian_product(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        params: pd.DataFrame,
        param_ranges: dict[str, list],
    ):
        """Test that all combinations given as one joint axis give exactly the same result as separate keys.

        The rows are in the order of `itertools.product`, so the combinations are evaluated in the same order and
        ties between grid candidates (here, `baseline` and `amplitude` under the correlation loss) are resolved the
        same way.

        """
        observed = _oracle.predict(stimulus, params, frames=_oracle.impulse_frames())
        points = np.array(list(product(param_ranges["mu_x"], param_ranges["mu_y"])), dtype=float)
        joint_ranges = {("mu_x", "mu_y"): points} | _without(param_ranges, "mu_x", "mu_y")

        fitter = GridFitter(model=model, stimulus=stimulus)
        history_separate, params_separate = fitter.fit(observed, param_ranges, batch_size=20)
        history_joint, params_joint = fitter.fit(observed, joint_ranges, batch_size=20)

        pd.testing.assert_frame_equal(params_joint, params_separate)
        np.testing.assert_array_equal(history_joint.history["loss"], history_separate.history["loss"])

    @pytest.mark.parametrize("batch_size", [None, 7])
    def test_recovers_parameters_from_points(  # noqa: PLR0913 (too many arguments in function definition)
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        params: pd.DataFrame,
        param_ranges: dict[str, list],
        points: np.ndarray,
        batch_size: int | None,
    ):
        """Test that the grid search recovers the pRF centers from a list of irregular points.

        A `batch_size` of 7 does not divide the grid size, so the rows of the points are split across batches and
        the final batch is smaller.

        """
        observed = _oracle.predict(stimulus, params, frames=_oracle.impulse_frames())
        joint_ranges = _without(param_ranges, "mu_x", "mu_y") | {("mu_x", "mu_y"): points}

        _, grid_params = GridFitter(model=model, stimulus=stimulus).fit(observed, joint_ranges, batch_size=batch_size)

        check_params = ["mu_x", "mu_y", "sigma"]
        np.testing.assert_allclose(grid_params[check_params], params[check_params])

    def test_recovers_parameters_from_grid_values_prf_points(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        params: pd.DataFrame,
        param_ranges: dict[str, list],
        points: np.ndarray,
    ):
        """Test that the values from `grid_values_prf_points` can be passed to the grid search as they are.

        The sigma values are set to the true sizes (1, 2, and 3) so that the search can recover them exactly; the
        default values come from the stimulus and need not include them.

        """
        observed = _oracle.predict(stimulus, params, frames=_oracle.impulse_frames())
        values = grid_values_prf_points(stimulus, points, num_sigma=3, sigma_range=(1.0, 3.0), log_sigma=False)
        parameter_values = values | _without(param_ranges, "mu_x", "mu_y", "sigma")

        _, grid_params = GridFitter(model=model, stimulus=stimulus).fit(observed, parameter_values)

        check_params = ["mu_x", "mu_y", "sigma"]
        np.testing.assert_allclose(grid_params[check_params], params[check_params])

    def test_points_are_not_crossed(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        params: pd.DataFrame,
        param_ranges: dict[str, list],
    ):
        """Test that only the given points are candidates, not the combinations of their coordinates.

        Crossing the coordinates of the points would give the true centers (-1, 1) and (1, -1), which are not
        among the points, so every estimated center has to be one of the points instead.

        """
        observed = _oracle.predict(stimulus, params, frames=_oracle.impulse_frames())
        points = np.array([[-1.0, -1.0], [1.0, 1.0], [0.0, 0.0]])
        joint_ranges = {("mu_x", "mu_y"): points} | _without(param_ranges, "mu_x", "mu_y")

        _, grid_params = GridFitter(model=model, stimulus=stimulus).fit(observed, joint_ranges)

        estimated = grid_params[["mu_x", "mu_y"]].to_numpy()
        assert all(any(np.array_equal(center, point) for point in points) for center in estimated)

    def test_joint_axis_with_all_prf_parameters(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        params: pd.DataFrame,
        param_ranges: dict[str, list],
    ):
        """Test that a joint axis can hold complete candidates, including the pRF size."""
        observed = _oracle.predict(stimulus, params, frames=_oracle.impulse_frames())
        candidates = np.concatenate([params[["mu_x", "mu_y", "sigma"]].to_numpy(), [[2.0, 2.0, 0.5]]])
        joint_ranges = {("mu_x", "mu_y", "sigma"): candidates} | _without(param_ranges, "mu_x", "mu_y", "sigma")

        _, grid_params = GridFitter(model=model, stimulus=stimulus).fit(observed, joint_ranges)

        check_params = ["mu_x", "mu_y", "sigma"]
        np.testing.assert_allclose(grid_params[check_params], params[check_params])

    def test_columns_follow_the_order_of_the_keys(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        params: pd.DataFrame,
        param_ranges: dict[str, list],
    ):
        """Test that the estimates have one column per parameter, in the order of the keys and the tuple names.

        The points are a nested list rather than an array, and the tuple has the names in the reverse order of the
        model, to check that the columns are matched by name.

        """
        observed = _oracle.predict(stimulus, params, frames=_oracle.impulse_frames())
        joint_ranges = (
            {"sigma": param_ranges["sigma"]}
            | {("mu_y", "mu_x"): [[1.0, -1.0], [-1.0, 1.0], [0.0, 0.0]]}
            | _without(param_ranges, "mu_x", "mu_y", "sigma")
        )

        _, grid_params = GridFitter(model=model, stimulus=stimulus).fit(observed, joint_ranges)

        expected_columns = ["sigma", "mu_y", "mu_x", *_without(param_ranges, "mu_x", "mu_y", "sigma")]
        assert list(grid_params.columns) == expected_columns
        np.testing.assert_allclose(grid_params[["mu_x", "mu_y"]], params[["mu_x", "mu_y"]])

    def test_scalar_values_are_one_value(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        params: pd.DataFrame,
        param_ranges: dict[str, list],
    ):
        """Test that a single value for a parameter gives the same result as a list with that value."""
        observed = _oracle.predict(stimulus, params, frames=_oracle.impulse_frames())
        scalar_ranges = {name: values[0] if len(values) == 1 else values for name, values in param_ranges.items()} | {
            "baseline": 0.0,
            "amplitude": 1.0,
        }
        list_ranges = param_ranges | {"baseline": [0.0], "amplitude": [1.0]}

        fitter = GridFitter(model=model, stimulus=stimulus)
        history_scalar, params_scalar = fitter.fit(observed, scalar_ranges, batch_size=20)
        history_list, params_list = fitter.fit(observed, list_ranges, batch_size=20)

        pd.testing.assert_frame_equal(params_scalar, params_list)
        np.testing.assert_array_equal(history_scalar.history["loss"], history_list.history["loss"])

    @pytest.mark.parametrize("batch_size", [20, 7])
    def test_compiled_and_eager_searches_agree(  # noqa: PLR0913 (too many arguments in function definition)
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        params: pd.DataFrame,
        param_ranges: dict[str, list],
        points: np.ndarray,
        batch_size: int,
    ):
        """Test that compiling the batch evaluation does not change the result with a joint axis.

        A mean squared error loss is used so that `baseline` and `amplitude` are identifiable and no tie-break
        decides the result (see :class:`TestGridFitterCompiledStep`).

        """
        observed = model(stimulus, params)
        loss = keras.losses.MeanSquaredError(reduction="none")
        joint_ranges = {("mu_x", "mu_y"): points} | _without(param_ranges, "mu_x", "mu_y")

        _, compiled = GridFitter(model=model, stimulus=stimulus, loss=loss, compile_step=True).fit(
            observed,
            joint_ranges,
            batch_size=batch_size,
        )
        _, eager = GridFitter(model=model, stimulus=stimulus, loss=loss, compile_step=False).fit(
            observed,
            joint_ranges,
            batch_size=batch_size,
        )

        pd.testing.assert_frame_equal(compiled, eager)

    @pytest.mark.parametrize(
        ("key", "values"),
        [
            # One row given as a 1D array instead of a 2D array with one row
            (("mu_x", "mu_y"), np.array([0.0, 0.0])),
            # More columns than names
            (("mu_x", "mu_y"), np.zeros((2, 3))),
            # Fewer columns than names
            (("mu_x", "mu_y"), np.zeros((2, 1))),
            # A tuple without names
            ((), np.zeros((2, 0))),
        ],
    )
    def test_joint_values_with_wrong_shape_raise(  # noqa: PLR0913 (too many arguments in function definition)
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        param_ranges: dict[str, list],
        observed: np.ndarray,
        key: tuple[str, ...],
        values: np.ndarray,
    ):
        """Test that the values of a tuple key must have one column per name."""
        fitter = GridFitter(model=model, stimulus=stimulus)

        with pytest.raises(ValueError, match="must be a 2D array with one column per parameter"):
            fitter.fit(observed, {key: values} | _without(param_ranges, "mu_x", "mu_y"))

    def test_string_key_with_2d_values_raises(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        param_ranges: dict[str, list],
        observed: np.ndarray,
    ):
        """Test that a string key with 2D values points to a tuple key instead of flattening the values."""
        fitter = GridFitter(model=model, stimulus=stimulus)

        with pytest.raises(ValueError, match="must be one-dimensional"):
            fitter.fit(observed, param_ranges | {"sigma": np.ones((2, 2))})

    @pytest.mark.parametrize(
        ("key", "values"),
        [
            ("sigma", []),
            (("mu_x", "mu_y"), np.zeros((0, 2))),
        ],
    )
    def test_empty_values_raise(  # noqa: PLR0913 (too many arguments in function definition)
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        param_ranges: dict[str, list],
        observed: np.ndarray,
        key: str | tuple[str, ...],
        values: list | np.ndarray,
    ):
        """Test that a key without values raises rather than searching an empty grid."""
        fitter = GridFitter(model=model, stimulus=stimulus)
        names = key if isinstance(key, tuple) else (key,)

        with pytest.raises(ValueError, match="are empty"):
            fitter.fit(observed, {key: values} | _without(param_ranges, *names))

    def test_parameter_in_more_than_one_key_raises(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        param_ranges: dict[str, list],
        observed: np.ndarray,
    ):
        """Test that a parameter cannot be both in a string key and in a tuple key."""
        fitter = GridFitter(model=model, stimulus=stimulus)
        joint_ranges = param_ranges | {("mu_x", "sigma"): np.ones((2, 2))}

        with pytest.raises(ValueError, match="in more than one key: mu_x, sigma"):
            fitter.fit(observed, joint_ranges)

    def test_unknown_name_in_tuple_key_raises(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        param_ranges: dict[str, list],
        observed: np.ndarray,
    ):
        """Test that a misspelled name inside a tuple key is reported like a misspelled string key."""
        fitter = GridFitter(model=model, stimulus=stimulus)
        joint_ranges = {("mu_x", "mu_yy"): np.zeros((2, 2))} | _without(param_ranges, "mu_x", "mu_y")

        with pytest.raises(ValueError, match=r"'mu_yy' \(did you mean 'mu_y'\?\)"):
            fitter.fit(observed, joint_ranges)

    @pytest.mark.parametrize(
        "rows",
        [
            # The offending row first and last, on an axis shorter than the longest one
            [[-1.0, 0.9], [6.0, 0.9]],
            [[6.0, 0.9], [-1.0, 0.9]],
        ],
    )
    def test_out_of_domain_value_in_joint_axis_raises(
        self,
        stimulus: PRFStimulus,
        model: Gaussian2DPRFModel,
        param_ranges: dict[str, list],
        observed: np.ndarray,
        rows: list[list[float]],
    ):
        """Test that the rows of a joint axis are checked against the model domain like a single parameter.

        A non-positive `delay` leaves the gamma density undefined (see
        :meth:`TestGridFitterValidation.test_out_of_domain_parameter_raises`).

        """
        fitter = GridFitter(model=model, stimulus=stimulus)
        joint_ranges = {("delay", "dispersion"): rows} | _without(param_ranges, "delay", "dispersion")

        with pytest.raises(ValueError, match="must be > 0"):
            fitter.fit(observed, joint_ranges)
