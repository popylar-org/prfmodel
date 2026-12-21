"""Tests that models can be used by external estimation tools (issue #44).

External estimation tools (e.g., numpyro, blackjax, or tensorflow-probability) do not go through the prfmodel
fitters. They call a model with their own backend tensors and differentiate (and often compile and vectorize) the
result. The supported entry point for this is :meth:`call` with a :class:`~prfmodel.utils.TensorFrame` of backend
tensors, because :meth:`__call__` converts the prediction to NumPy, which detaches it from the gradient.

These tests do what such a tool does, without depending on the tool itself:

- Differentiate a loss through :meth:`call` with the backend's own autodiff (`jax.grad`, `tf.GradientTape`, or
  `torch.autograd`) and compare the gradient against finite differences.
- On JAX, compile with `jax.jit` and vectorize with `jax.vmap`, as numpyro and blackjax do.

"""

from collections.abc import Callable
from collections.abc import Iterator
from typing import NamedTuple
import keras
import numpy as np
import pytest
from keras import ops
from prfmodel.examples import load_2d_prf_bar_stimulus
from prfmodel.models.csf import CSFModel
from prfmodel.models.prf import DelayedNormGaussian2DPRFModel
from prfmodel.models.prf import DivNormGaussian2DPRFModel
from prfmodel.models.prf import DoG2DPRFModel
from prfmodel.models.prf import Gaussian1DPRFModel
from prfmodel.models.prf import Gaussian2DCSSPRFModel
from prfmodel.models.prf import Gaussian2DCSTPRFModel
from prfmodel.models.prf import Gaussian2DPRFModel
from prfmodel.stimuli import CSFStimulus
from prfmodel.stimuli import PRFStimulus
from prfmodel.typing import Tensor
from prfmodel.utils import TensorFrame

BACKEND = keras.backend.backend()

skip_unless_jax = pytest.mark.skipif(BACKEND != "jax", reason="numpyro and blackjax require the JAX backend")


# Stimuli -------------------------------------------------------------------------------------------------------


def _prf_2d_stimulus() -> PRFStimulus:
    # Same subset as tests.conftest.PRFStimulusSetup: one vertical and one horizontal bar sweep
    stimulus = load_2d_prf_bar_stimulus()
    assert isinstance(stimulus, PRFStimulus)

    return PRFStimulus(
        design=stimulus.design[25:75],
        grid=stimulus.grid,
        frame_duration=1.0,
        dimension_labels=stimulus.dimension_labels,
    )


def _prf_1d_stimulus() -> PRFStimulus:
    # A bar of width 2 sweeping forward and back across 10 positions
    num_positions = 10
    positions = list(range(num_positions - 1)) + list(range(num_positions - 2, -1, -1))
    design = np.zeros((len(positions), num_positions))

    for frame, pos in enumerate(positions):
        design[frame, pos : pos + 2] = 1.0

    return PRFStimulus(
        design=design,
        grid=np.expand_dims(np.arange(num_positions, dtype=float), 1),
        frame_duration=1.0,
    )


def _csf_stimulus() -> CSFStimulus:
    return CSFStimulus(
        sf=np.array([0.5, 1.0, 3.0, 6.0, 12.0, 3.0, 1.0, 0.5]),
        contrast=np.array([5.0, 10.0, 20.0, 40.0, 80.0, 40.0, 10.0, 5.0]),
        frame_duration=1.0,
    )


# Model cases ---------------------------------------------------------------------------------------------------

# Parameter values are taken from the tests of the respective models.

_HRF = {
    "delay": [6.0, 7.0, 5.0],
    "dispersion": [0.9, 1.0, 0.8],
    "undershoot": [12.0, 11.0, 13.0],
    "u_dispersion": [0.9, 1.0, 0.8],
    "ratio": [0.48, 0.48, 0.48],
    "weight_deriv": [0.5, 0.5, 0.5],
}


class _Case(NamedTuple):
    model: Callable
    stimulus: Callable[[], PRFStimulus | CSFStimulus]
    params: dict[str, list[float]]


CASES = {
    "gaussian_2d": _Case(
        Gaussian2DPRFModel,
        _prf_2d_stimulus,
        {
            "mu_x": [0.0, 1.0, 0.0],
            "mu_y": [1.0, 0.0, 0.0],
            "sigma": [1.0, 2.0, 3.0],
            **_HRF,
            "baseline": [0.0, 0.1, 0.2],
            "amplitude": [1.1, 1.0, 0.9],
        },
    ),
    "gaussian_1d": _Case(
        Gaussian1DPRFModel,
        _prf_1d_stimulus,
        {
            "mu": [2.0, 5.0, 7.0],
            "sigma": [1.0, 2.0, 3.0],
            **_HRF,
            "baseline": [0.0, 0.1, 0.2],
            "amplitude": [1.1, 1.0, 0.9],
        },
    ),
    "css_2d": _Case(
        Gaussian2DCSSPRFModel,
        _prf_2d_stimulus,
        {
            "mu_x": [0.0, 1.0, 0.0],
            "mu_y": [1.0, 0.0, 0.0],
            "sigma": [1.0, 2.0, 3.0],
            **_HRF,
            "baseline": [0.0, 0.1, 0.2],
            "amplitude": [0.11, 0.2, 0.27],
            "n": [0.9, 1.1, 0.1],
        },
    ),
    "dog_2d": _Case(
        DoG2DPRFModel,
        _prf_2d_stimulus,
        {
            "mu_x": [0.0, 1.0, 0.0],
            "mu_y": [1.0, 0.0, 0.0],
            "sigma_center": [1.0, 1.5, 2.0],
            "sigma_surround": [2.0, 3.0, 4.0],
            **_HRF,
            "amplitude_center": [1.1, 1.0, 0.9],
            "amplitude_surround": [0.5, 0.3, 0.1],
            "baseline": [0.0, 0.1, 0.2],
        },
    ),
    "div_norm_2d": _Case(
        DivNormGaussian2DPRFModel,
        _prf_2d_stimulus,
        {
            "mu_x": [0.0, 1.0, 0.0],
            "mu_y": [1.0, 0.0, 0.0],
            "sigma_activation": [1.0, 1.5, 2.0],
            "sigma_normalization": [2.0, 3.0, 4.0],
            **_HRF,
            "weight_deriv": [-0.5, -0.5, -0.5],
            "amplitude_activation": [1.1, 1.0, 0.9],
            "baseline_activation": [0.0, 0.1, 0.5],
            "amplitude_normalization": [10.0, 5.0, 20.0],
            "baseline_normalization": [20.0, 10.0, 5.0],
            "baseline": [-0.5, 0.5, 2.0],
        },
    ),
    "delayed_norm_2d": _Case(
        DelayedNormGaussian2DPRFModel,
        _prf_2d_stimulus,
        {
            "mu_x": [0.0, 1.0, 0.0],
            "mu_y": [1.0, 0.0, 0.0],
            "sigma": [1.0, 1.5, 2.0],
            "delay": [0.05, 0.05, 0.05],
            "dispersion": [0.9, 0.9, 0.9],
            "undershoot": [12.0, 11.0, 13.0],
            "u_dispersion": [0.9, 1.0, 0.8],
            "ratio": [0.48, 0.48, 0.48],
            "weight_deriv": [0.0, 0.0, 0.0],
            "n": [2.0, 2.0, 2.0],
            "dispersion_normalization": [0.1, 0.1, 0.1],
            "sigma_saturation": [1.0, 1.0, 1.0],
            "amplitude": [1.0, 1.0, 1.0],
            "baseline": [0.0, 0.0, 0.0],
        },
    ),
    "cst_2d": _Case(
        Gaussian2DCSTPRFModel,
        _prf_2d_stimulus,
        {
            "n": [0.5, 0.8, 1.0],
            "amplitude_sustained": [1.0, 0.5, 2.0],
            "amplitude_transient": [0.5, 1.0, 0.0],
            "mu_x": [0.0, 1.0, 0.0],
            "mu_y": [1.0, 0.0, 0.0],
            "sigma": [1.0, 1.5, 2.0],
            "time_to_peak": [4.0, 5.0, 6.0],
            **_HRF,
            "weight_deriv": [-0.5, -0.5, -0.5],
            "baseline": [-0.5, 0.5, 2.0],
        },
    ),
    "csf": _Case(
        CSFModel,
        _csf_stimulus,
        {
            "cs_peak": [100.0, 150.0, 80.0],
            "sf_peak": [2.5, 3.0, 4.0],
            "width_r": [1.28, 1.5, 1.0],
            "slope_crf": [2.0, 2.0, 3.0],
            "baseline": [0.0, 0.0, 0.0],
            "amplitude": [1.0, 1.0, 1.0],
            "delay": [6.0, 6.0, 6.0],
            "dispersion": [1.0, 1.0, 1.0],
            "undershoot": [16.0, 16.0, 16.0],
            "u_dispersion": [1.0, 1.0, 1.0],
            "ratio": [0.1667, 0.1667, 0.1667],
            "weight_deriv": [0.0, 0.0, 0.0],
        },
    ),
}

parametrize_case = pytest.mark.parametrize("case_name", list(CASES))


# Helpers -------------------------------------------------------------------------------------------------------


class _Problem(NamedTuple):
    """A model set up the way an external tool sees it: a function of a dictionary of parameter tensors."""

    predict: Callable[[dict], Tensor]
    loss: Callable[[dict], Tensor]
    params: dict[str, np.ndarray]
    dtype: str


def _to_tensors(arrays: dict[str, np.ndarray], dtype: str) -> dict[str, Tensor]:
    return {name: ops.convert_to_tensor(val, dtype=dtype) for name, val in arrays.items()}


def _make_problem(case_name: str, dtype: str) -> _Problem:
    case = CASES[case_name]
    model = case.model()
    stimulus_tensors = case.stimulus().to_tensors(dtype)

    missing = set(model.parameter_names) - set(case.params)
    assert not missing, f"Test case '{case_name}' lacks parameters {missing}"

    params = {name: np.asarray(case.params[name], dtype=dtype) for name in model.parameter_names}

    def predict(tensors: dict) -> Tensor:
        return model.call(stimulus_tensors, TensorFrame(tensors, dtype=dtype))

    # A loss against a fixed noisy target, so that every parameter gets a generic, nonzero gradient
    prediction = ops.convert_to_numpy(predict(_to_tensors(params, dtype)))
    rng = np.random.default_rng(0)
    target = ops.convert_to_tensor(
        prediction + rng.normal(scale=prediction.std() + 1e-3, size=prediction.shape),
        dtype=dtype,
    )

    def loss(tensors: dict) -> Tensor:
        return ops.sum(ops.square(predict(tensors) - target))

    return _Problem(predict, loss, params, dtype)


def _value_and_grad(
    loss: Callable[[dict], Tensor],
    params: dict[str, np.ndarray],
    dtype: str,
) -> tuple[float, dict[str, np.ndarray]]:
    """Differentiate `loss` with the backend's own autodiff, as an external tool would."""
    tensors = _to_tensors(params, dtype)

    if BACKEND == "jax":
        import jax  # noqa: PLC0415 (backend-specific import)

        value, grads = jax.value_and_grad(loss)(tensors)

    elif BACKEND == "tensorflow":
        import tensorflow as tf  # noqa: PLC0415 (backend-specific import)

        with tf.GradientTape() as tape:
            tape.watch(list(tensors.values()))
            value = loss(tensors)

        grads = tape.gradient(value, tensors)

    elif BACKEND == "torch":
        import torch  # noqa: PLC0415 (backend-specific import)

        tensors = {name: val.requires_grad_() for name, val in tensors.items()}
        value = loss(tensors)
        grads = dict(zip(tensors, torch.autograd.grad(value, list(tensors.values()), allow_unused=True), strict=True))

    else:
        msg = f"Backend '{BACKEND}' is not supported."
        raise ValueError(msg)

    # A disconnected parameter has no gradient (None on TensorFlow and PyTorch); report it as zero so that the
    # comparison with finite differences flags it
    grads_np = {
        name: np.zeros_like(params[name]) if grad is None else ops.convert_to_numpy(grad)
        for name, grad in grads.items()
    }

    return float(ops.convert_to_numpy(value)), grads_np


def _finite_difference_grad(
    loss: Callable[[dict], Tensor],
    params: dict[str, np.ndarray],
    dtype: str,
) -> dict[str, np.ndarray]:
    """Central finite differences of `loss`, one parameter value at a time."""

    def evaluate(arrays: dict[str, np.ndarray]) -> float:
        return float(ops.convert_to_numpy(loss(_to_tensors(arrays, dtype))))

    grads = {}

    for name, values in params.items():
        grad = np.zeros_like(values)

        for i, value in enumerate(values):
            step = 1e-6 * max(1.0, abs(float(value)))
            plus = values.copy()
            minus = values.copy()
            plus[i] += step
            minus[i] -= step
            grad[i] = (evaluate({**params, name: plus}) - evaluate({**params, name: minus})) / (2.0 * step)

        grads[name] = grad

    return grads


@pytest.fixture
def _jax_x64() -> Iterator[None]:
    """Enable float64 on JAX for the duration of a test; JAX silently computes in float32 otherwise."""
    if BACKEND != "jax":
        yield
        return

    import jax  # noqa: PLC0415 (backend-specific import)

    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)

    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


# Tests ---------------------------------------------------------------------------------------------------------


@parametrize_case
class TestGradients:
    """Compute gradients through `call` using the backend's autodiff.

    Used by tensorflow-probability, numpyro, and blackjax.
    """

    @pytest.mark.float64
    @pytest.mark.usefixtures("_jax_x64")
    @pytest.mark.xfail(
        BACKEND == "torch",
        reason="float64 predictions on torch are only float32-precise, so finite differences are noisy (see #158)",
        strict=True,
    )
    def test_gradients_match_finite_differences(self, case_name: str):
        """Test that every parameter receives the correct gradient."""
        problem = _make_problem(case_name, "float64")

        _, grads = _value_and_grad(problem.loss, problem.params, problem.dtype)
        expected = _finite_difference_grad(problem.loss, problem.params, problem.dtype)

        scale = max(1.0, *(float(np.abs(grad).max()) for grad in expected.values()))

        for name in problem.params:
            np.testing.assert_allclose(
                grads[name],
                expected[name],
                rtol=1e-4,
                atol=1e-6 * scale,
                err_msg=f"Gradient of '{name}' does not match finite differences",
            )

    def test_gradients_are_finite_in_float32(self, case_name: str):
        """Test that gradients are finite at the default precision, which external tools typically use."""
        problem = _make_problem(case_name, "float32")

        value, grads = _value_and_grad(problem.loss, problem.params, problem.dtype)

        assert np.isfinite(value)

        for name, grad in grads.items():
            assert np.all(np.isfinite(grad)), f"Gradient of '{name}' is not finite: {grad}"

    def test_scalar_parameters(self, case_name: str):
        """Test that a single unit can be passed as scalars, which is how samplers pass one voxel's parameters."""
        problem = _make_problem(case_name, "float32")

        as_vectors = {name: val[:1] for name, val in problem.params.items()}
        as_scalars = {name: val[0] for name, val in problem.params.items()}

        np.testing.assert_allclose(
            ops.convert_to_numpy(problem.predict(_to_tensors(as_scalars, problem.dtype))),
            ops.convert_to_numpy(problem.predict(_to_tensors(as_vectors, problem.dtype))),
            rtol=1e-6,
        )


@skip_unless_jax
@parametrize_case
class TestJAXTransforms:
    """JAX transformations that numpyro and blackjax apply to the model."""

    def test_jit_matches_eager(self, case_name: str):
        """Test that the compiled prediction equals the eager one."""
        import jax  # noqa: PLC0415 (backend-specific import)

        problem = _make_problem(case_name, "float32")
        tensors = _to_tensors(problem.params, problem.dtype)

        np.testing.assert_allclose(
            ops.convert_to_numpy(jax.jit(problem.predict)(tensors)),
            ops.convert_to_numpy(problem.predict(tensors)),
            rtol=1e-4,
            atol=1e-5,
        )

    def test_jit_grad_matches_eager_grad(self, case_name: str):
        """Test that the compiled gradient equals the eager one."""
        import jax  # noqa: PLC0415 (backend-specific import)

        problem = _make_problem(case_name, "float32")
        tensors = _to_tensors(problem.params, problem.dtype)

        compiled = jax.jit(jax.grad(problem.loss))(tensors)
        eager = jax.grad(problem.loss)(tensors)

        for name in problem.params:
            eager_grad = ops.convert_to_numpy(eager[name])
            np.testing.assert_allclose(
                ops.convert_to_numpy(compiled[name]),
                eager_grad,
                rtol=1e-3,
                atol=1e-3 * (float(np.abs(eager_grad).max()) + 1e-6),
                err_msg=f"Compiled gradient of '{name}' differs from the eager one",
            )

    def test_vmap_over_chains(self, case_name: str):
        """Test that predictions vectorize over a leading batch axis, as when running several chains at once."""
        import jax  # noqa: PLC0415 (backend-specific import)

        problem = _make_problem(case_name, "float32")
        # A second chain with slightly different parameter values
        chains = [problem.params, {name: val * 1.05 + 0.01 for name, val in problem.params.items()}]
        stacked = {name: np.stack([chain[name] for chain in chains]) for name in problem.params}

        batched = jax.vmap(problem.predict)(_to_tensors(stacked, problem.dtype))

        for i, chain in enumerate(chains):
            np.testing.assert_allclose(
                ops.convert_to_numpy(batched[i]),
                ops.convert_to_numpy(problem.predict(_to_tensors(chain, problem.dtype))),
                rtol=1e-4,
                atol=1e-5,
            )
