"""Tests for the string representation of model, fitter, and related classes."""

import importlib
import inspect
import pkgutil
import re
import sys
import numpy as np
import pytest
from keras import ops
import prfmodel
from prfmodel.fitters import GridFitter
from prfmodel.fitters import GridHistory
from prfmodel.fitters import LeastSquaresFitter
from prfmodel.fitters import LeastSquaresHistory
from prfmodel.fitters import SGDFitter
from prfmodel.fitters import SGDHistory
from prfmodel.fitters.adapter import Adapter
from prfmodel.fitters.adapter import ParameterConstraint
from prfmodel.fitters.adapter import ParameterTransform
from prfmodel.fitters.losses import CorrelationLoss
from prfmodel.impulse import DerivativeTwoGammaImpulse
from prfmodel.impulse import HRFLibraryImpulse
from prfmodel.impulse import ShiftedGammaImpulse
from prfmodel.impulse import SustainedImpulse
from prfmodel.impulse import TransientImpulse
from prfmodel.impulse import TwoGammaImpulse
from prfmodel.models.cf import CFStimulusEncoder
from prfmodel.models.cf import GaussianCFModel
from prfmodel.models.cf import GaussianCFTuning
from prfmodel.models.cf.canonical import CanonicalCFModel
from prfmodel.models.compression import CompressiveEncoder
from prfmodel.models.csf import CSFModel
from prfmodel.models.csf import CSFTuning
from prfmodel.models.csf.canonical import CanonicalCSFModel
from prfmodel.models.prf import CSTPRFModel
from prfmodel.models.prf import DelayedNormGaussian2DPRFModel
from prfmodel.models.prf import DelayedNormPRFModel
from prfmodel.models.prf import DivNormGaussian2DPRFModel
from prfmodel.models.prf import DivNormPRFModel
from prfmodel.models.prf import DoG2DPRFModel
from prfmodel.models.prf import Gaussian1DPRFModel
from prfmodel.models.prf import Gaussian1DPRFTuning
from prfmodel.models.prf import Gaussian2DCSSPRFModel
from prfmodel.models.prf import Gaussian2DCSTPRFModel
from prfmodel.models.prf import Gaussian2DPRFModel
from prfmodel.models.prf import Gaussian2DPRFTuning
from prfmodel.models.prf import PRFStimulusEncoder
from prfmodel.models.prf import VonMises1DPRFModel
from prfmodel.models.prf import VonMises1DPRFTuning
from prfmodel.models.prf.canonical import CanonicalPRFModel
from prfmodel.models.prf.canonical import CenterSurroundPRFModel
from prfmodel.protocols import ModelProtocol
from prfmodel.regressors import AdditiveRegressors
from prfmodel.regressors import ConvolvedRegressors
from prfmodel.regressors import RegressorsList
from prfmodel.scaling import Baseline
from prfmodel.scaling import BaselineAmplitude
from prfmodel.stimuli import PRFStimulus

# Names that the string representations may refer to when they are evaluated
_NAMESPACE = {name: obj for name, obj in globals().items() if inspect.isclass(obj)}


def _models() -> list[ModelProtocol]:
    return [
        # Tuning models
        Gaussian2DPRFTuning(),
        Gaussian1DPRFTuning(),
        VonMises1DPRFTuning(),
        GaussianCFTuning(),
        CSFTuning(width_l=0.5, eps=1e-6),
        # Encoding models
        PRFStimulusEncoder(),
        CFStimulusEncoder(),
        CompressiveEncoder(PRFStimulusEncoder(), min_response=1e-5),
        # Scaling models
        Baseline(),
        BaselineAmplitude(),
        # Impulse models
        DerivativeTwoGammaImpulse(duration=20.0, offset=1.0, resolution=0.5, norm=None),
        TwoGammaImpulse(default_parameters="spm_hrf"),
        ShiftedGammaImpulse(),
        HRFLibraryImpulse(duration=40.0),
        SustainedImpulse(shape=8.0),
        TransientImpulse(inhibitory_shape=11.0),
        # Regressor models
        AdditiveRegressors(["motion_x", "motion_y"]),
        ConvolvedRegressors(["task"], impulse_model=TwoGammaImpulse()),
        RegressorsList([AdditiveRegressors(["motion_x"]), ConvolvedRegressors(["task"], TwoGammaImpulse())]),
        # Composite models
        CanonicalPRFModel(prf_model=Gaussian2DPRFTuning(), regressors_model=AdditiveRegressors(["motion_x"])),
        CanonicalCFModel(cf_model=GaussianCFTuning(), scaling_model=None),
        CanonicalCSFModel(csf_model=CSFTuning(), impulse_model=None),
        CenterSurroundPRFModel(prf_model=Gaussian2DPRFTuning(), shared_params=["mu_x", "mu_y"]),
        DivNormPRFModel(prf_model=Gaussian2DPRFTuning(), shared_params=["mu_x", "mu_y"]),
        DelayedNormPRFModel(prf_model=Gaussian2DPRFTuning()),
        CSTPRFModel(prf_model=Gaussian2DPRFTuning(), min_response=1e-5),
        Gaussian2DPRFModel(),
        Gaussian1DPRFModel(),
        VonMises1DPRFModel(),
        DoG2DPRFModel(),
        Gaussian2DCSSPRFModel(),
        DivNormGaussian2DPRFModel(),
        DelayedNormGaussian2DPRFModel(),
        Gaussian2DCSTPRFModel(),
        GaussianCFModel(),
        CSFModel(width_l=0.5),
    ]


@pytest.mark.parametrize("model", _models(), ids=lambda model: type(model).__name__)
def test_repr_shows_all_constructor_arguments(model: ModelProtocol):
    """Test that the representation names the model class and each of its constructor arguments."""
    result = repr(model)

    assert result.startswith(f"{type(model).__name__}(")

    params = list(inspect.signature(type(model).__init__).parameters.values())[1:]  # Skip 'self'

    for param in params:
        if param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            assert f"{param.name}=" in result


@pytest.mark.parametrize("model", _models(), ids=lambda model: type(model).__name__)
def test_repr_round_trip(model: ModelProtocol):
    """Test that evaluating the representation creates a model with the same representation."""
    model_2 = eval(repr(model), _NAMESPACE)  # noqa: S307

    assert type(model_2) is type(model)
    assert repr(model_2) == repr(model)


@pytest.mark.parametrize("model", _models(), ids=lambda model: type(model).__name__)
def test_str_equals_repr(model: ModelProtocol):
    """Test that printing a model shows its representation."""
    assert str(model) == repr(model)


def _concrete_model_classes() -> set[type]:
    """Find all public, non-abstract model classes in the package."""
    # Import public modules so that all model classes are defined; private modules are imported by their packages,
    # and some (e.g., backend-specific ones) cannot be imported with every backend
    for module_info in pkgutil.walk_packages(prfmodel.__path__, prefix="prfmodel."):
        if not any(part.startswith("_") for part in module_info.name.split(".")):
            importlib.import_module(module_info.name)

    classes: set[type] = set()
    stack = [ModelProtocol]

    while stack:
        cls = stack.pop()
        for subclass in cls.__subclasses__():
            stack.append(subclass)
            # Classes that are not attributes of their module (e.g., defined in doctests) are not part of the package
            module = sys.modules.get(subclass.__module__)
            if (
                subclass.__module__.startswith("prfmodel.")
                and getattr(module, subclass.__name__, None) is subclass
                and not subclass.__name__.startswith("_")
                and not inspect.isabstract(subclass)
                and subclass.__name__ != "CompositeModelProtocol"
            ):
                classes.add(subclass)

    return classes


def test_models_cover_all_model_classes():
    """Test that each model class is in '_models', so that the tests above check its representation."""
    missing = _concrete_model_classes() - {type(model) for model in _models()}

    assert not missing, f"Add these model classes to '_models' in {__name__}: {sorted(c.__name__ for c in missing)}"


def test_repr_without_arguments():
    """Test the representation of a model without constructor arguments."""
    assert repr(Gaussian2DPRFTuning()) == "Gaussian2DPRFTuning()"


def test_repr_with_arguments():
    """Test the representation of a model with constructor arguments."""
    assert repr(CSFTuning(width_l=0.5)) == "CSFTuning(width_l=0.5, eps=1e-10)"


def test_repr_private_attributes():
    """Test that arguments stored as private attributes are shown under their argument names."""
    model = DerivativeTwoGammaImpulse(duration=20.0, offset=1.0, resolution=0.5, default_parameters=None)

    assert repr(model) == (
        "DerivativeTwoGammaImpulse(duration=20.0, offset=1.0, resolution=0.5, norm='sum', default_parameters=None)"
    )


@pytest.mark.parametrize("impulse_class", [TwoGammaImpulse, DerivativeTwoGammaImpulse])
def test_repr_default_parameters_name(impulse_class: type):
    """Test that default parameters given by name are shown by that name instead of their values."""
    assert repr(impulse_class()).endswith("default_parameters='glover_hrf')")
    assert repr(impulse_class(default_parameters="spm_hrf")).endswith("default_parameters='spm_hrf')")


def test_repr_default_parameters_changed():
    """Test that the values are shown when the default parameters were changed after construction."""
    model = TwoGammaImpulse()
    model.default_parameters = {**model.default_parameters, "delay": 5.0}

    assert "default_parameters={" in repr(model)
    assert "'delay': 5.0" in repr(model)


def test_repr_regressors():
    """Test the representation of regressor models that store their arguments under other names."""
    model = RegressorsList([AdditiveRegressors(["a", "b"]), AdditiveRegressors(["c"])])

    assert repr(model) == (
        "RegressorsList(regressors=[AdditiveRegressors(names=['a', 'b']), AdditiveRegressors(names=['c'])])"
    )


def test_repr_composite():
    """Test that a composite model shows the representations of its submodels."""
    model = CanonicalPRFModel(prf_model=Gaussian2DPRFTuning(), impulse_model=None, scaling_model=None)

    assert repr(model) == (
        "CanonicalPRFModel(prf_model=Gaussian2DPRFTuning(), encoding_model=PRFStimulusEncoder(), impulse_model=None, "
        "scaling_model=None, regressors_model=None)"
    )


def test_repr_csf_model():
    """Test that the CSF model shows the argument it passes on to its tuning model."""
    model = CSFModel(width_l=0.5, impulse_model=None, scaling_model=None)

    assert repr(model) == "CSFModel(width_l=0.5, impulse_model=None, scaling_model=None, regressors_model=None)"


# Fitters and related classes


@pytest.fixture
def stimulus() -> PRFStimulus:
    """Small 2D pRF stimulus."""
    x = np.linspace(-1.0, 1.0, 5)
    y = np.linspace(-1.0, 1.0, 4)
    xv, yv = np.meshgrid(x, y)
    grid = np.stack((yv, xv), axis=-1)
    return PRFStimulus(design=np.zeros((3, len(y), len(x))), grid=grid, frame_duration=1.0)


@pytest.fixture
def fitter_model() -> Gaussian2DPRFModel:
    """Gaussian 2D pRF model without an impulse model."""
    return Gaussian2DPRFModel(impulse_model=None)


def test_repr_stimulus_shapes(stimulus: PRFStimulus):
    """Test that the stimulus used in the fitter tests is shown with the shapes of its arrays."""
    assert "design=array[3, 4, 5]" in str(stimulus)


def test_repr_grid_fitter(fitter_model: Gaussian2DPRFModel, stimulus: PRFStimulus):
    """Test that the grid fitter shows its model, the stimulus array shapes, and the default loss."""
    result = repr(GridFitter(model=fitter_model, stimulus=stimulus, dtype="float32"))

    assert result.startswith(f"GridFitter(model={fitter_model!r}, stimulus={stimulus}, ")
    assert "loss=CorrelationLoss(pairwise=True" in result
    assert result.endswith("compile_step=False, dtype='float32')")


def test_repr_least_squares_fitter(fitter_model: Gaussian2DPRFModel, stimulus: PRFStimulus):
    """Test the representation of the least squares fitter."""
    fitter = LeastSquaresFitter(model=fitter_model, stimulus=stimulus, dtype="float32")

    assert repr(fitter) == f"LeastSquaresFitter(model={fitter_model!r}, stimulus={stimulus}, dtype='float32')"


def test_repr_sgd_fitter(fitter_model: Gaussian2DPRFModel, stimulus: PRFStimulus):
    """Test that the SGD fitter shows its arguments instead of the Keras model representation."""
    adapter = Adapter(ParameterConstraint(["sigma"], lower=0.0))
    result = repr(SGDFitter(model=fitter_model, stimulus=stimulus, adapter=adapter, dtype="float32"))

    assert result.startswith(f"SGDFitter(model={fitter_model!r}, stimulus={stimulus}, adapter={adapter!r}, ")
    assert "optimizer=Adam(" in result
    assert "loss=MeanSquaredError(" in result
    assert result.endswith("compile_step=False, dtype='float32')")


def test_repr_parameter_transform():
    """Test that the transformation functions are shown by their names."""
    transform = ParameterTransform(["sigma"], ops.log, ops.exp)

    assert repr(transform) == "ParameterTransform(parameter_names=['sigma'], transform_fun=log, inverse_fun=exp)"


def test_repr_parameter_constraint():
    """Test that the constraint does not show its internal default bound function."""
    constraint = ParameterConstraint(["sigma"], lower=0.0)

    assert repr(constraint) == (
        "ParameterConstraint(parameter_names=['sigma'], lower=0.0, upper=None, bound_fun=None, margin=None)"
    )


def test_repr_adapter():
    """Test that the adapter shows its transformations."""
    adapter = Adapter([ParameterConstraint(["sigma"], lower=0.0, upper=10.0, margin=0.01)])

    assert repr(adapter) == (
        "Adapter(transforms=[ParameterConstraint(parameter_names=['sigma'], lower=0.0, upper=10.0, bound_fun=None, "
        "margin=0.01)])"
    )
    assert repr(Adapter()) == "Adapter(transforms=[])"


def test_repr_correlation_loss():
    """Test that the correlation loss shows `pairwise` and its Keras configuration."""
    result = repr(CorrelationLoss(pairwise=True, reduction="none"))

    assert result.startswith("CorrelationLoss(pairwise=True, ")
    assert "reduction='none'" in result


def test_repr_correlation_loss_arguments_once():
    """Test that each argument of the correlation loss is included only once in its representation."""
    loss = CorrelationLoss(pairwise=True, reduction="none")
    result = repr(loss)

    for key in loss.get_config():
        matches = re.findall(rf"[(\s]{re.escape(key)}=", result)
        assert len(matches) == 1, f"Argument '{key}' is not included exactly once in {result}"


@pytest.mark.parametrize("history_class", [GridHistory, LeastSquaresHistory])
def test_repr_batch_history(history_class: type):
    """Test that the grid and least squares histories show the shapes of their metrics."""
    assert repr(history_class({"loss": np.zeros(5)})) == f"{history_class.__name__}(history={{'loss': array[5]}})"
    assert repr(history_class(None)) == f"{history_class.__name__}(history=None)"


def test_repr_sgd_history():
    """Test that the SGD history shows the number of values per metric and the number of steps."""
    history = SGDHistory()
    history.on_step_end(0, {"loss": 1.0})
    history.on_step_end(1, {"loss": 0.5})

    assert repr(history) == "SGDHistory(history={'loss': list[2]}, step=list[2])"
