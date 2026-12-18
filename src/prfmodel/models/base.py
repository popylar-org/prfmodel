"""Generic abstract base classes for tuning, stimulus encoder, and canonical models.

Classes in this module inherit from :class:`~prfmodel.protocols.ModelProtocol` that requires them to implement a
:attr:`~prfmodel.protocols.ModelProtocol.parameter_names` property.

They are abstract base classes, meaning that they
cannot be instantiated on their own but are intended as parent classes that define attributes and methods that are
shared by all child classes. For example, :class:`~prfmodel.models.base.BaseTuning` defines that all child
classes must implement a :meth:`~prfmodel.models.base.BaseTuning.call` method that takes a tensor-holding
stimulus and set of tensor parameters as input. However, it leaves it up to each child class to define how input
stimulus and parameters are used to make model predictions.

All base classes have a concrete user-facing ``__call__`` method
(e.g., :meth:`~prfmodel.models.base.BaseTuning.__call__`) that takes non-tensor arguments and
performs validation checks. This method calls the abstract ``call`` method that must be implemented by each child
class and only accepts tensor arguments to enable backend compilation.

The user-facing :meth:`__call__` returns a :class:`numpy.ndarray`, while ``call`` returns a backend tensor.
Backend tensors are an implementation detail below ``call``: converting the result keeps predictions usable with
:mod:`numpy`, :mod:`matplotlib` and :mod:`scipy` without a manual conversion, and works on GPU for every backend.
Because :meth:`__call__` validates a :class:`pandas.DataFrame` and reads values back to Python, it can never be part
of a traced graph anyway. Code that needs a tensor, needs to stay differentiable, or runs inside a fitter must call
``call`` directly.

Validation checks that read a value back to a Python `bool` are done in `__call__` only, because `call` may be traced.

Classes in this module are also generic with respect to the input stimulus. This means that child classes must specify
which user-facing and tensor-holding stimulus types :meth:`__call__` and :meth:`call` take as input.

An exception is :class:`~prfmodel.models.base.BaseCanonical` which is a composite model class that is intended for
holding and calling submodels that inherit from :class:`~prfmodel.protocols.ModelProtocol`. Child classes must only
define the :meth:`call` method and optionally the :attr:`_additional_parameter_names` attribute. The composite model
class collects the parameter names of all submodels and performs validation checks on them.

"""

import math
import warnings
from abc import abstractmethod
from typing import Generic
from typing import TypeVar
from typing import cast
import numpy as np
import pandas as pd
from keras import ops
from prfmodel._docstring import doc
from prfmodel.exceptions import ResolutionMismatchWarning
from prfmodel.impulse.base import BaseImpulse
from prfmodel.protocols import CompositeModelProtocol
from prfmodel.protocols import ModelProtocol
from prfmodel.regressors.base import BaseRegressors
from prfmodel.regressors.base import _extract_regressor_design
from prfmodel.regressors.base import _validate_regressors_argument
from prfmodel.stimuli import Stimulus
from prfmodel.stimuli import StimulusTensors
from prfmodel.typing import Tensor
from prfmodel.utils import TensorFrame
from prfmodel.utils import as_tensor_frame
from prfmodel.utils import get_dtype

S = TypeVar("S", bound=Stimulus)
"""User-facing stimulus type, e.g. :class:`~prfmodel.stimuli.PRFStimulus`."""

T = TypeVar("T", bound=StimulusTensors)
"""Tensor-holding stimulus type, e.g. :class:`~prfmodel.stimuli.PRFStimulusTensors`.

'S.to_tensors()' always returns the matching 'T', e.g., 'PRFStimulus.to_tensors' returns a
'PRFStimulusTensors'.
"""


class BaseTuning(ModelProtocol, Generic[S, T]):
    """
    Generic abstract base class for neuron population tuning models.

    A tuning model takes a stimulus and parameters as input and predicts how the sensitivity of a neuron population
    varies across the feature space the stimulus is defined on. It returns a tuning profile conditional on its
    parameters. The definition of the tuning profile varies between stimulus feature spaces. For example, for 2D
    population receptive field (pRF) tuning models, the tuning profile is a Gaussian density defined over x- and y-
    coordinates.

    Notes
    -----
    This class cannot be instantiated on its own. It can only be used as a parent class to create custom tuning
    models. Subclasses must override the abstract :attr:`parameter_names` property and the :meth:`call` method,
    and must be defined with a specific user-facing stimulus type and its matching tensor-holding type.
    See :mod:`~prfmodel.models.base` for details.

    Do not override :meth:`__call__`. It is the public facade that validates the parameters, resolves the dtype
    and converts both the stimulus and the parameters to tensors before handing them to :meth:`call`, then
    converts the result back to a :class:`numpy.ndarray`.

    Examples
    --------
    Reimplement a 2D isotropic Gaussian pRF tuning model for a :class:`~prfmodel.stimuli.PRFStimulus`.

    >>> import pandas as pd
    >>> from prfmodel.examples import load_2d_prf_bar_stimulus
    >>> from prfmodel.stimuli import PRFStimulus, PRFStimulusTensors
    >>> from prfmodel.models.prf import predict_gaussian_response
    >>> # Define custom child class
    >>> class CustomGaussian2DTuning(BaseTuning[PRFStimulus, PRFStimulusTensors]):
    ...     @property
    ...     def parameter_names(self):
    ...         return ["mu_y", "mu_x", "sigma"]
    ...     def call(self, stimulus, parameters):
    ...         return predict_gaussian_response(
    ...             stimulus.grid, parameters[["mu_y", "mu_x"]], parameters[["sigma"]]
    ...         )
    >>> # Load example pRF stimulus
    >>> stimulus = load_2d_prf_bar_stimulus()
    >>> # Define parameters
    >>> params = pd.DataFrame({
    ...     "mu_y": [0.0, 1.0],
    ...     "mu_x": [1.0, 0.0],
    ...     "sigma": [1.0, 1.5],
    ... })
    >>> # Create child model instance
    >>> model = CustomGaussian2DTuning()
    >>> # Make model prediction for example stimulus
    >>> resp = model(stimulus, params)
    >>> print(resp.shape)  # (num_units, num_y, num_x)
    (2, 128, 128)

    """

    @doc
    def __call__(self, stimulus: S, parameters: pd.DataFrame, dtype: str | None = None) -> np.ndarray:
        """
        Predict the model response for a stimulus.

        This is the public entry point. It accepts the user-facing types, validates them, converts them to
        tensors and delegates the arithmetic to :meth:`call`, then returns the result as a
        :class:`numpy.ndarray`. Subclasses implement :meth:`call`, not this method. Use :meth:`call` when a
        backend tensor is required.

        Parameters
        ----------
        %(stimulus)s
        %(parameters)s
        %(dtype)s

        Returns
        -------
        numpy.ndarray
            Model predictions of shape `(num_units, ...)` and dtype `dtype`. The number of units is the
            number of rows in `parameters`. The number and size of other axes depends on the stimulus.

        Raises
        ------
        %(raises_missing_parameters)s

        """
        dtype = get_dtype(dtype)
        self.check_parameter_names(parameters)
        self.check_parameter_values(parameters)

        return ops.convert_to_numpy(
            self.call(
                cast("T", stimulus.to_tensors(dtype)),
                as_tensor_frame(parameters[self.parameter_names], dtype),
            ),
        )

    @doc
    @abstractmethod
    def call(self, stimulus: T, parameters: TensorFrame) -> Tensor:
        """
        Predict the model response from tensors.

        Parameters
        ----------
        %(stimulus_tensors)s
        %(parameters_tensors)s

        Returns
        -------
        :data:`prfmodel.typing.Tensor`
            Model predictions of shape `(num_units, ...)`.

        Notes
        -----
        Implementations must be traceable by a backend compiler, because this is the method the fitters
        wrap in ``tf.function`` or ``jax.jit``. In practice: use :mod:`keras.ops` only, never :mod:`numpy`
        or :mod:`pandas`, and never branch on a tensor *value*. Branching on a tensor *shape* is fine, since shapes are
        known at trace time. Checks that need concrete values belong in :meth:`__call__`.

        """


class BaseStimulusEncoder(ModelProtocol, Generic[S, T]):
    """
    Generic abstract base class for encoding model responses with a stimulus.

    A stimulus encoder takes a model response and stimulus as input and predicts a stimulus-encoded model response.

    Notes
    -----
    Cannot be instantiated on its own.
    Can only be used as a parent class to create custom stimulus encoding models.
    Subclasses must override the abstract :attr:`parameter_names` property and the :meth:`call` method, and
    must be defined with a specific stimulus type and its matching tensor-holding type.
    See :mod:`~prfmodel.models.base` for details.

    Do not override :meth:`__call__`; it is the public facade that validates and converts before delegating
    to :meth:`call`, and returns a :class:`numpy.ndarray`.

    Examples
    --------
    Reimplement a stimulus encoder for a :class:`~prfmodel.stimuli.PRFStimulus` that encodes the response
    by multiplying with the stimulus design and summing over the spatial dimensions.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from prfmodel.examples import load_2d_prf_bar_stimulus
    >>> from prfmodel.stimuli import PRFStimulus, PRFStimulusTensors
    >>> from prfmodel.models.prf import encode_prf_response
    >>> class CustomPRFStimulusEncoder(BaseStimulusEncoder[PRFStimulus, PRFStimulusTensors]):
    ...     @property
    ...     def parameter_names(self):
    ...         return []
    ...     def call(self, stimulus, response, parameters):
    ...         return encode_prf_response(response, stimulus.design, dtype=parameters.dtype)
    >>> stimulus = load_2d_prf_bar_stimulus()
    >>> response = np.ones((3, 128, 128))  # dummy response of shape (num_units, num_y, num_x)
    >>> params = pd.DataFrame()
    >>> encoder = CustomPRFStimulusEncoder()
    >>> encoded = encoder(stimulus, response, params)
    >>> print(encoded.shape)  # (num_units, num_frames)
    (3, 170)

    """

    @doc
    def __call__(
        self,
        stimulus: S,
        response: Tensor | np.ndarray,
        parameters: pd.DataFrame,
        dtype: str | None = None,
    ) -> np.ndarray:
        """Encode a model response with a stimulus.

        This is the public entry point; subclasses implement :meth:`call` instead. Use :meth:`call` when a
        backend tensor is required.

        Parameters
        ----------
        %(stimulus)s
        response : :data:`prfmodel.typing.Tensor` or numpy.ndarray
            Model response.
        %(parameters)s
        %(dtype)s

        Returns
        -------
        numpy.ndarray
            The stimulus encoded model response with shape `(num_units, ...)` dtype `dtype`. The number of units is
            the number of rows in :attr:`parameters`. The number and size of other axes depends on the stimulus and the
            response.

        Raises
        ------
        %(raises_missing_parameters)s

        """
        dtype = get_dtype(dtype)
        self.check_parameter_names(parameters)
        self.check_parameter_values(parameters)

        return ops.convert_to_numpy(
            self.call(
                cast("T", stimulus.to_tensors(dtype)),
                ops.convert_to_tensor(response, dtype=dtype),
                as_tensor_frame(parameters[self.parameter_names], dtype),
            ),
        )

    @doc
    @abstractmethod
    def call(self, stimulus: T, response: Tensor, parameters: TensorFrame) -> Tensor:
        """Encode a model response with a stimulus, from tensors.

        Parameters
        ----------
        %(stimulus_tensors)s
        response : :data:`prfmodel.typing.Tensor`
            Model response.
        %(parameters_tensors)s

        Returns
        -------
        :data:`prfmodel.typing.Tensor`
            The stimulus encoded model response with shape `(num_units, ...)`.

        Notes
        -----
        Implementations must be traceable by a backend compiler. See
        :meth:`BaseTuning.call` for details.

        """


class BaseCanonical(CompositeModelProtocol, Generic[S, T]):
    """
    Generic abstract base class for creating canonical models.

    A canonical model combines multiple submodels and defines how they interact to make a combined prediction.

    Parameters
    ----------
    **models
        Submodels to be combined into the canonical model. All submodel classes must inherit from
        :class:`~prfmodel.protocols.ModelProtocol`.

    Raises
    ------
    TypeError
        If submodel classes do not inherit from :class:`~prfmodel.protocols.ModelProtocol`.

    Notes
    -----
    Cannot be instantiated on its own. Can only be used as a parent class to create custom canonical models.
    Subclasses must override the abstract :meth:`call` method and must be defined with a specific stimulus type
    and its matching tensor-holding type. Do not override :meth:`__call__`; it returns a
    :class:`numpy.ndarray`, while :meth:`call` returns a backend tensor.

    Inside :meth:`call`, invoke submodels through *their* :meth:`call` as well, not through the user-facing
    :meth:`__call__`.

    Examples
    --------
    Create a canonical model that combines a :class:`~prfmodel.models.prf.Gaussian2DPRFTuning` and a
    :class:`~prfmodel.models.prf.PRFStimulusEncoder`. The :attr:`parameter_names` property automatically
    aggregates the unique parameter names from all submodels.

    >>> import pandas as pd
    >>> from prfmodel.examples import load_2d_prf_bar_stimulus
    >>> from prfmodel.stimuli import PRFStimulus, PRFStimulusTensors
    >>> from prfmodel.models.prf import Gaussian2DPRFTuning, PRFStimulusEncoder
    >>> class CanonicalPRFModel(BaseCanonical[PRFStimulus, PRFStimulusTensors]):
    ...     def call(self, stimulus, parameters, regressors=None):
    ...         response = self.models["prf_model"].call(stimulus, parameters)
    ...         return self.models["encoding_model"].call(stimulus, response, parameters)
    >>> model = CanonicalPRFModel(
    ...     prf_model=Gaussian2DPRFTuning(),
    ...     encoding_model=PRFStimulusEncoder(),
    ... )
    >>> model.parameter_names
    ['mu_y', 'mu_x', 'sigma']
    >>> stimulus = load_2d_prf_bar_stimulus()
    >>> params = pd.DataFrame({"mu_y": [0.0, 1.0], "mu_x": [1.0, 0.0], "sigma": [1.0, 1.5]})
    >>> resp = model(stimulus, params)
    >>> print(resp.shape)  # (num_units, num_frames)
    (2, 170)

    """

    def __init__(self, **models: ModelProtocol | None):
        super().__init__()

        if models:
            self.models = models

    @doc
    def __call__(
        self,
        stimulus: S,
        parameters: pd.DataFrame,
        regressors: pd.DataFrame | None = None,
        dtype: str | None = None,
    ) -> np.ndarray:
        """
        Predict a canonical model response to a stimulus.

        This is the public entry point; subclasses implement :meth:`call` instead. Use :meth:`call` when a
        backend tensor is required, for example inside a fitter or another model's :meth:`call`.

        Parameters
        ----------
        %(stimulus)s
        %(parameters)s
        %(regressors_canonical)s
        %(dtype)s

        Returns
        -------
        %(predicted_response_2d_array)s

        Raises
        ------
        %(raises_missing_parameters)s

        Warns
        -----
        %(warns_resolution_mismatch)s

        """
        dtype = get_dtype(dtype)
        regressors_model = cast("BaseRegressors | None", self.models.get("regressors_model"))

        self.check_stimulus(stimulus)
        self.check_parameter_names(parameters)
        self.check_parameter_values(parameters)
        _validate_regressors_argument(regressors_model, regressors)

        return ops.convert_to_numpy(
            self.call(
                cast("T", stimulus.to_tensors(dtype)),
                as_tensor_frame(parameters[self.get_consumed_parameter_names(parameters)], dtype),
                _extract_regressor_design(regressors_model, regressors, dtype),
            ),
        )

    @doc
    def check_stimulus(self, stimulus: S) -> None:
        """Check that the impulse submodels are sampled at the frame duration of the stimulus.

        Impulse submodels without an explicit :attr:`~prfmodel.impulse.base.BaseImpulse.resolution` are
        sampled at the frame duration of the stimulus in :meth:`call` and always pass this check. Stimuli without a
        frame duration (e.g., :class:`~prfmodel.stimuli.CFStimulus`) are not checked.

        Parameters
        ----------
        %(stimulus)s

        Warns
        -----
        ResolutionMismatchWarning
            When an impulse submodel has an explicit resolution that differs from the frame duration of
            `stimulus`.

        """
        frame_duration: float | None = getattr(stimulus, "frame_duration", None)

        if frame_duration is None:
            return

        for name, model in self.models.items():
            if not isinstance(model, BaseImpulse) or model.resolution is None:
                continue

            # The relative tolerance accepts frame durations read from single precision file headers
            if not math.isclose(model.resolution, frame_duration, rel_tol=1e-6):
                msg = (
                    f"Submodel '{name}' has a resolution of {model.resolution} s but the stimulus has a frame "
                    f"duration of {frame_duration} s, so they are convolved on different time axes. Create "
                    f"'{name}' without a resolution to sample it at the frame duration of the stimulus or set "
                    f"resolution={frame_duration}."
                )
                warnings.warn(message=msg, category=ResolutionMismatchWarning, stacklevel=3)

    @doc
    @abstractmethod
    def call(self, stimulus: T, parameters: TensorFrame, regressors: TensorFrame | None = None) -> Tensor:
        """
        Predict a canonical model response from tensors.

        Parameters
        ----------
        %(stimulus_tensors)s
        %(parameters_tensors)s
        %(regressors_tensors)s

        Returns
        -------
        %(predicted_response_2d)s

        Notes
        -----
        %(call_external_tools)s

        For example, with the JAX backend, the gradient of a squared error loss with respect to the
        parameters of a :class:`~prfmodel.models.prf.Gaussian2DPRFModel`:

        .. code-block:: python

            import jax
            import jax.numpy as jnp
            from prfmodel.utils import TensorFrame

            stimulus_tensors = stimulus.to_tensors()

            def loss(params):  # params: dict of parameter name -> array of shape (num_units,)
                prediction = model.call(stimulus_tensors, TensorFrame(params))
                return jnp.sum((prediction - data) ** 2)

            grads = jax.grad(loss)(params)  # dict with the same keys as params

        Implementations must be traceable by a backend compiler, and must reach submodels through their
        :meth:`call` rather than through :meth:`__call__`. See :meth:`BaseTuning.call`.

        """
