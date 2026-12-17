"""Canonical population receptive field (pRF) models.

This module contains models that combine multiple exchangeable submodels in a way that is considered "canonical".

"""

import warnings
from abc import abstractmethod
from collections.abc import Generator
from typing import ClassVar
from typing import cast
from keras import ops
from prfmodel._docstring import doc
from prfmodel.exceptions import ResolutionMismatchWarning
from prfmodel.impulse import DerivativeTwoGammaImpulse
from prfmodel.impulse import SustainedImpulse
from prfmodel.impulse import TransientImpulse
from prfmodel.impulse import convolve_prf_impulse_response
from prfmodel.impulse.base import BaseImpulse
from prfmodel.models.base import BaseCanonical
from prfmodel.models.base import BaseStimulusEncoder
from prfmodel.models.base import BaseTuning
from prfmodel.protocols import ModelProtocol
from prfmodel.regressors.base import BaseRegressors
from prfmodel.regressors.base import _normalize_regressors_model
from prfmodel.scaling import Baseline
from prfmodel.scaling import BaselineAmplitude
from prfmodel.scaling.base import BaseScaling
from prfmodel.stimuli import PRFStimulus
from prfmodel.stimuli import PRFStimulusTensors
from prfmodel.typing import Tensor
from prfmodel.utils import TensorFrame
from prfmodel.utils import normalize_response
from ._stimulus_encoding import PRFStimulusEncoder


@doc
class CanonicalPRFModel(BaseCanonical[PRFStimulus, PRFStimulusTensors]):
    """
    Canonical population receptive field (pRF) model.

    Combines a pRF tuning, encoding, impulse, scaling, and regressors model.

    Parameters
    ----------
    %(model_prf)s
    %(model_encoding_prf)s
    %(model_impulse)s
    %(model_scaling)s
    %(model_regressors)s

    Notes
    -----
    The model predicts a response in these steps:

    1. The pRF tuning model predicts a tuning profile for the stimulus grid.
    2. The encoding model encodes the tuning profile with the stimulus design.
    3. The encoded response is convolved with the impulse response (optional).
    4. The scaling model scales the response (optional).
    5. The regressors model adds a linear combination of regressors (optional).

    """

    @doc
    def __init__(
        self,
        prf_model: BaseTuning,
        encoding_model: BaseStimulusEncoder | type[BaseStimulusEncoder] = PRFStimulusEncoder,
        impulse_model: BaseImpulse | type[BaseImpulse] | None = DerivativeTwoGammaImpulse,
        scaling_model: BaseScaling | type[BaseScaling] | None = BaselineAmplitude,
        regressors_model: BaseRegressors | list[BaseRegressors] | None = None,
    ):
        if encoding_model is not None and isinstance(encoding_model, type):
            encoding_model = encoding_model()

        if impulse_model is not None and isinstance(impulse_model, type):
            impulse_model = impulse_model()

        if scaling_model is not None and isinstance(scaling_model, type):
            scaling_model = scaling_model()

        regressors_model = _normalize_regressors_model(regressors_model)

        super().__init__(
            prf_model=prf_model,
            encoding_model=encoding_model,
            impulse_model=impulse_model,
            scaling_model=scaling_model,
            regressors_model=regressors_model,
        )

    @doc
    def call(
        self,
        stimulus: PRFStimulusTensors,
        parameters: TensorFrame,
        regressors: TensorFrame | None = None,
    ) -> Tensor:
        """
        Predict the pRF model response to a stimulus.

        Parameters
        ----------
        %(stimulus_prf_tensors)s
        %(parameters_tensors)s
        %(regressors_tensors)s

        Returns
        -------
        %(predicted_response_2d)s

        """
        dtype = parameters.dtype

        prf_model = cast("BaseTuning", self.models["prf_model"])
        response = prf_model.call(stimulus, parameters)
        encoding_model = cast("BaseStimulusEncoder", self.models["encoding_model"])
        response = encoding_model.call(stimulus, response, parameters)

        if self.models["impulse_model"] is not None:
            impulse_model = cast("BaseImpulse", self.models["impulse_model"]).at_resolution(stimulus.frame_duration)
            impulse_response = impulse_model.call(parameters)
            response = convolve_prf_impulse_response(response, impulse_response, dtype=dtype)

        if self.models["scaling_model"] is not None:
            temporal_model = cast("BaseScaling", self.models["scaling_model"])
            response = temporal_model.call(response, parameters)

        if self.models["regressors_model"] is not None and regressors is not None:
            regressors_model = cast("BaseRegressors", self.models["regressors_model"])
            response = response + regressors_model.call(regressors, parameters)

        return response


class _BaseDualPRFModel(BaseCanonical[PRFStimulus, PRFStimulusTensors]):
    """Shared base for dual pRF models that combine two encoded pRF tuning profiles.

    Concrete subclasses run two pRF tuning profiles through stimulus encoding (via the shared
    :meth:`_predict_single_response`), combine them in :meth:`_combine_responses`, and then share the common
    impulse-convolution, scaling, and regressor tail implemented in :meth:`__call__`.

    Subclasses configure the parameter contract with two class attributes: ``_response_suffixes`` (the two
    suffixes appended to non-shared pRF parameters) and ``_combine_param_names`` (the extra parameter columns that
    :meth:`_combine_responses` consumes).

    """

    _tuning_suffixes: ClassVar[tuple[str, str]]
    _combine_param_names: ClassVar[tuple[str, ...]]

    def __init__(  # noqa: PLR0913 (too many arguments)
        self,
        prf_model: BaseTuning,
        shared_params: list[str] | None = None,
        encoding_model: BaseStimulusEncoder | type[BaseStimulusEncoder] = PRFStimulusEncoder,
        impulse_model: BaseImpulse | type[BaseImpulse] | None = DerivativeTwoGammaImpulse,
        scaling_model: BaseScaling | type[BaseScaling] | None = Baseline,
        regressors_model: BaseRegressors | list[BaseRegressors] | None = None,
    ):
        shared_params = shared_params or []

        if encoding_model is not None and isinstance(encoding_model, type):
            encoding_model = encoding_model()

        if impulse_model is not None and isinstance(impulse_model, type):
            impulse_model = impulse_model()

        if scaling_model is not None and isinstance(scaling_model, type):
            scaling_model = scaling_model()

        regressors_model = _normalize_regressors_model(regressors_model)

        invalid = [p for p in shared_params if p not in prf_model.parameter_names]

        if invalid:
            msg = f"Shared parameters {invalid} not found in 'prf_model.parameter_names' {prf_model.parameter_names}"
            raise ValueError(msg)

        self.shared_params = list(shared_params)

        non_shared = [p for p in prf_model.parameter_names if p not in self.shared_params]
        collision = {f"{p}_{suffix}" for p in non_shared for suffix in self._tuning_suffixes} & set(
            self._combine_param_names,
        )
        if collision:
            msg = (
                f"Suffixed pRF parameter(s) {sorted(collision)} collide with the combination parameters "
                f"{list(self._combine_param_names)}; rename the pRF parameter or add it to 'shared_params'."
            )
            raise ValueError(msg)

        shared = set(self.shared_params)
        first, second = self._tuning_suffixes

        suffixed = [p if p in shared else f"{p}_{first}" for p in prf_model.parameter_names]
        suffixed.extend(f"{p}_{second}" for p in prf_model.parameter_names if p not in shared)

        combine = list(self._combine_param_names)

        self._additional_parameter_names = (*suffixed, *combine)

        super().__init__(
            prf_model=prf_model,
            encoding_model=encoding_model,
            impulse_model=impulse_model,
            scaling_model=scaling_model,
            regressors_model=regressors_model,
        )

    def _iter_models(self) -> Generator[ModelProtocol]:
        for name, model in self.models.items():
            if name != "prf_model" and model is not None:
                yield model

    def _predict_single_encoded_response(
        self,
        stimulus: PRFStimulusTensors,
        parameters: TensorFrame,
        suffix: str,
        dtype: str,
    ) -> Tensor:
        """Predict a single encoded pRF model response.

        Shared parameters are taken as-is; non-shared parameters are read from the ``{param}_{suffix}`` columns.
        Only the columns the pRF model consumes are gathered, avoiding a copy of the full parameter frame.

        Gathered into a fresh :class:`~prfmodel.utils.TensorFrame` because the pRF tuning submodel expects its own
        unsuffixed parameter names.

        """
        prf_model = cast("BaseTuning", self.models["prf_model"])
        shared = set(self.shared_params)

        params_single = TensorFrame(
            {
                param: parameters[param if param in shared else f"{param}_{suffix}"]
                for param in prf_model.parameter_names
            },
            dtype=dtype,
        )

        response = prf_model.call(stimulus, params_single)

        encoding_model = cast("BaseStimulusEncoder", self.models["encoding_model"])

        return encoding_model.call(stimulus, response, parameters)

    @abstractmethod
    def _combine_responses(
        self,
        stimulus: PRFStimulusTensors,
        parameters: TensorFrame,
        dtype: str,
    ) -> Tensor:
        """Combine the two encoded pRF model responses into a single response before the impulse/scaling tail."""

    @doc
    def call(
        self,
        stimulus: PRFStimulusTensors,
        parameters: TensorFrame,
        regressors: TensorFrame | None = None,
    ) -> Tensor:
        """
        Predict the combined dual pRF model response to a stimulus.

        Parameters
        ----------
        %(stimulus_prf_tensors)s
        %(parameters_tensors)s
        %(regressors_tensors)s

        Returns
        -------
        %(predicted_response_2d)s

        """
        dtype = parameters.dtype

        response = self._combine_responses(stimulus, parameters, dtype)

        if self.models["impulse_model"] is not None:
            impulse_model = cast("BaseImpulse", self.models["impulse_model"]).at_resolution(stimulus.frame_duration)
            impulse_response = impulse_model.call(parameters)
            response = convolve_prf_impulse_response(response, impulse_response, dtype=dtype)

        if self.models["scaling_model"] is not None:
            scaling_model = cast("BaseScaling", self.models["scaling_model"])
            response = scaling_model.call(response, parameters)

        if self.models["regressors_model"] is not None and regressors is not None:
            regressors_model = cast("BaseRegressors", self.models["regressors_model"])
            response = response + regressors_model.call(regressors, parameters)

        return response


@doc
class CenterSurroundPRFModel(_BaseDualPRFModel):
    """
    Center-surround population receptive field (pRF) model.

    Subtracts a surround from a center pRF tuning profile and combines the difference with an encoding, impulse,
    scaling, and regressors model. Both profiles come from ``prf_model`` but have separate parameters.

    Parameters
    ----------
    %(model_prf)s
    %(shared_params)s
    %(model_encoding_prf)s
    %(model_impulse)s
    %(model_scaling_baseline)s
    %(model_regressors)s

    Notes
    -----
    The model predicts a response in these steps:

    1. The pRF tuning model predicts a center and a surround tuning profile for the stimulus grid.
    2. The encoding model encodes both tuning profiles with the stimulus design.
    3. The encoded responses are scaled with separate amplitudes and the surround is subtracted from the center:
       :math:`a_c r_c - a_s r_s`.
    4. The combined response is convolved with the impulse response (optional).
    5. The scaling model scales the response (optional).
    6. The regressors model adds a linear combination of regressors (optional).

    Non-shared pRF parameters get the suffixes ``_center`` and ``_surround``. The model adds the parameters
    ``amplitude_center`` (:math:`a_c`) and ``amplitude_surround`` (:math:`a_s`).

    """

    _tuning_suffixes: ClassVar[tuple[str, str]] = ("center", "surround")
    _combine_param_names: ClassVar[tuple[str, ...]] = ("amplitude_center", "amplitude_surround")

    def _combine_responses(
        self,
        stimulus: PRFStimulusTensors,
        parameters: TensorFrame,
        dtype: str,
    ) -> Tensor:
        amplitude_center = parameters[["amplitude_center"]]
        amplitude_surround = parameters[["amplitude_surround"]]

        response_center = amplitude_center * self._predict_single_encoded_response(
            stimulus,
            parameters,
            "center",
            dtype,
        )
        response_surround = amplitude_surround * self._predict_single_encoded_response(
            stimulus,
            parameters,
            "surround",
            dtype,
        )

        return response_center - response_surround


@doc
class DivNormPRFModel(_BaseDualPRFModel):
    r"""
    Divisive normalization population receptive field (pRF) model.

    Performs divisive normalization between an activation (numerator) and a normalization (denominator) pRF tuning
    profile and combines the result with an encoding, impulse, scaling, and regressors model. Both profiles come
    from ``prf_model`` but have separate parameters.

    Parameters
    ----------
    %(model_prf)s
    %(shared_params)s
    %(model_encoding_prf)s
    %(model_impulse)s
    %(model_scaling_baseline)s
    %(model_regressors)s
    min_baseline_normalization : float, default=1e-10
        Lower bound applied to ``baseline_normalization`` before it is used. Keeps the :math:`b / d` offset term
        finite when ``baseline_normalization`` is zero.

    Notes
    -----
    The model predicts a response in these steps:

    1. The pRF tuning model predicts an activation and a normalization tuning profile for the stimulus grid.
    2. The encoding model encodes both tuning profiles with the stimulus design.
    3. The encoded responses are combined as :math:`(a r_a + b) / (c r_n + d) - b / d`.
    4. The combined response is convolved with the impulse response (optional).
    5. The scaling model scales the response (optional).
    6. The regressors model adds a linear combination of regressors (optional).

    Non-shared pRF parameters get the suffixes ``_activation`` and ``_normalization``. The model adds the parameters
    ``amplitude_activation`` (:math:`a`), ``baseline_activation`` (:math:`b`), ``amplitude_normalization``
    (:math:`c`), and ``baseline_normalization`` (:math:`d`).

    """

    _tuning_suffixes: ClassVar[tuple[str, str]] = ("activation", "normalization")
    _combine_param_names: ClassVar[tuple[str, ...]] = (
        "amplitude_activation",
        "amplitude_normalization",
        "baseline_activation",
        "baseline_normalization",
    )

    def __init__(  # noqa: PLR0913 (too many arguments)
        self,
        prf_model: BaseTuning,
        shared_params: list[str] | None = None,
        encoding_model: BaseStimulusEncoder | type[BaseStimulusEncoder] = PRFStimulusEncoder,
        impulse_model: BaseImpulse | type[BaseImpulse] | None = DerivativeTwoGammaImpulse,
        scaling_model: BaseScaling | type[BaseScaling] | None = Baseline,
        regressors_model: BaseRegressors | list[BaseRegressors] | None = None,
        min_baseline_normalization: float = 1e-10,
    ):
        self.min_baseline_normalization = min_baseline_normalization

        super().__init__(
            prf_model=prf_model,
            shared_params=shared_params,
            encoding_model=encoding_model,
            impulse_model=impulse_model,
            scaling_model=scaling_model,
            regressors_model=regressors_model,
        )

    def _combine_responses(
        self,
        stimulus: PRFStimulusTensors,
        parameters: TensorFrame,
        dtype: str,
    ) -> Tensor:
        a = parameters[["amplitude_activation"]]
        c = parameters[["amplitude_normalization"]]

        b = parameters[["baseline_activation"]]
        d = parameters[["baseline_normalization"]]
        d = ops.maximum(d, self.min_baseline_normalization)

        response_activation = a * self._predict_single_encoded_response(stimulus, parameters, "activation", dtype) + b
        response_normalization = (
            c * self._predict_single_encoded_response(stimulus, parameters, "normalization", dtype) + d
        )

        return response_activation / response_normalization - b / d


@doc
class DelayedNormPRFModel(BaseCanonical[PRFStimulus, PRFStimulusTensors]):
    r"""
    Delayed gain normalization population receptive field (pRF) model.

    Combines a pRF tuning, encoding, impulse, scaling, and regressors model with a delayed normalization stage to
    form a delayed gain normalization (DGN) model [1]_. The DGN-specific parameters ``n``,
    ``dispersion_normalization``, and ``sigma_saturation`` belong to this class; the pRF tuning parameters come
    from ``prf_model``.

    Parameters
    ----------
    %(model_prf)s
    %(model_encoding_prf)s
    %(model_impulse)s
    %(model_scaling)s
    %(model_regressors)s

    Notes
    -----
    The model predicts a response in these steps:

    1. The pRF tuning model predicts a tuning profile for the stimulus grid.
    2. The encoding model encodes the tuning profile with the stimulus design.
    3. The encoded response is convolved with the impulse response :math:`h_1`, giving :math:`L(t)`.
    4. :math:`L(t)` is convolved with :math:`h_2(t) = \exp(-t / \tau_2)`, giving :math:`g(t)`.
    5. The responses are combined as :math:`R(t) = |L(t)|^n / (\sigma^n + |g(t)|^n)`.
    6. The scaling model scales the response (optional).
    7. The regressors model adds a linear combination of regressors (optional).

    Without an impulse model, steps 3 and 4 are skipped and :math:`g(t) = L(t)`.

    Here :math:`n`, :math:`\tau_2`, and :math:`\sigma` are ``n``, ``dispersion_normalization``, and
    ``sigma_saturation``. Zhou et al. [1]_ recommend the starting values (Fig. 2) ``n=2``,
    ``dispersion_normalization=0.1``, ``sigma_saturation=1``, ``delay=0.05`` (:math:`\tau_1`), and
    ``weight_deriv=0``.

    References
    ----------
    .. [1] Zhou J., Benson N.C., Kay K., Winawer J. (2019). Predicting neuronal dynamics with a
        delayed gain control model. *PLOS Computational Biology*, 15(9).
        https://doi.org/10.1371/journal.pcbi.1007484

    """

    _additional_parameter_names = ("n", "dispersion_normalization", "sigma_saturation")

    def __init__(
        self,
        prf_model: BaseTuning,
        encoding_model: BaseStimulusEncoder | type[BaseStimulusEncoder] = PRFStimulusEncoder,
        impulse_model: BaseImpulse | type[BaseImpulse] | None = DerivativeTwoGammaImpulse,
        scaling_model: BaseScaling | type[BaseScaling] | None = BaselineAmplitude,
        regressors_model: BaseRegressors | list[BaseRegressors] | None = None,
    ):
        if encoding_model is not None and isinstance(encoding_model, type):
            encoding_model = encoding_model()

        if impulse_model is not None and isinstance(impulse_model, type):
            impulse_model = impulse_model()

        if scaling_model is not None and isinstance(scaling_model, type):
            scaling_model = scaling_model()

        regressors_model = _normalize_regressors_model(regressors_model)

        super().__init__(
            prf_model=prf_model,
            encoding_model=encoding_model,
            impulse_model=impulse_model,
            scaling_model=scaling_model,
            regressors_model=regressors_model,
        )

    @doc
    def call(
        self,
        stimulus: PRFStimulusTensors,
        parameters: TensorFrame,
        regressors: TensorFrame | None = None,
    ) -> Tensor:
        """
        Predict the delayed gain normalization model response to a stimulus.

        Parameters
        ----------
        %(stimulus_prf_tensors)s
        %(parameters_tensors)s
        %(regressors_tensors)s

        Returns
        -------
        %(predicted_response_2d)s

        """
        dtype = parameters.dtype

        # pRF response + stimulus encoding
        prf_model = cast("BaseTuning", self.models["prf_model"])
        response = prf_model.call(stimulus, parameters)
        encoding_model = cast("BaseStimulusEncoder", self.models["encoding_model"])
        response = encoding_model.call(stimulus, response, parameters)

        impulse_model = cast("BaseImpulse", self.models["impulse_model"])

        # h₁ convolution → L(t)
        if impulse_model is not None:
            # Resolved once so that h₂ below is built on the same time axis as h₁
            impulse_model = impulse_model.at_resolution(stimulus.frame_duration)
            impulse_response = impulse_model.call(parameters)
            response = convolve_prf_impulse_response(response, impulse_response, dtype=dtype)

        # DGN parameters
        n = parameters[["n"]]
        dispersion_normalization = parameters[["dispersion_normalization"]]
        sigma_saturation = parameters[["sigma_saturation"]]

        # h₂ kernel → g(t) = L * h₂
        # Without an impulse model there is no time axis to build h₂ on, so the normalization stage is
        # deliberately skipped and the model reduces to a static saturating nonlinearity.
        if impulse_model is not None:
            t = impulse_model.get_frames(dtype)
            kernel = normalize_response(ops.exp(-t / dispersion_normalization), impulse_model.norm)
            g_t = convolve_prf_impulse_response(response, kernel, dtype=dtype)
        else:
            g_t = response

        # R(t) = |L(t)|ⁿ / (sigmaⁿ + |g(t)|ⁿ)
        # The absolute values follow Zhou et al. (2019) and are intentional: they keep the power law defined for
        # non-integer n, at the cost of rectifying negative deflections of L(t) and g(t).
        r_ln = ops.power(ops.abs(response), n)
        denominator = ops.power(sigma_saturation, n) + ops.power(ops.abs(g_t), n)
        response = r_ln / denominator

        if self.models["scaling_model"] is not None:
            scaling_model = cast("BaseScaling", self.models["scaling_model"])
            response = scaling_model.call(response, parameters)

        if self.models["regressors_model"] is not None and regressors is not None:
            regressors_model = cast("BaseRegressors", self.models["regressors_model"])
            response = response + regressors_model.call(regressors, parameters)

        return response


@doc
class CSTPRFModel(BaseCanonical[PRFStimulus, PRFStimulusTensors]):
    r"""
    Compressive spatiotemporal (CST) population receptive field (pRF) model.

    Combines a pRF tuning and encoding model with three temporal channels (sustained, on-transient, and
    off-transient) that share one spatial receptive field, followed by an impulse, scaling, and regressors
    model [1]_. Each channel response is rectified and compressed, and the channels are combined with separate
    weights.

    The model adds the parameters ``n``, ``amplitude_sustained``, and ``amplitude_transient``. Every other parameter
    is contributed by a submodel and changes when that submodel is replaced:

    - ``sustained_model`` and ``transient_model`` supply the channel timing parameter (``time_to_peak`` for the
      default :class:`~prfmodel.impulse.SustainedImpulse` and :class:`~prfmodel.impulse.TransientImpulse`).
    - ``prf_model`` supplies the pRF tuning parameters (``mu_y``, ``mu_x``, and ``sigma`` for
      :class:`~prfmodel.models.prf.Gaussian2DPRFTuning`).
    - ``impulse_model`` and ``scaling_model`` supply the rest (``weight_deriv`` and ``baseline`` for the
      defaults; the other impulse parameters are covered by its default parameter set).

    Parameters
    ----------
    %(model_prf)s
    %(model_encoding_prf)s
    sustained_model : BaseImpulse or type, default=SustainedImpulse
        An impulse model class or instance for the sustained channel :math:`h_1`. Model classes will be
        instantiated during initialization.
    transient_model : BaseImpulse or type, default=TransientImpulse
        An impulse model class or instance for the on-transient channel :math:`h_2`. Model classes will be
        instantiated during initialization. The off-transient channel is :math:`h_3 = -h_2`.
    %(model_impulse)s
    %(model_scaling_baseline)s
        The channel weights already provide amplitudes, so the default adds only an offset.
    %(model_regressors)s
    min_response : float, default=1e-10
        Lower bound of the rectifier before compression. A small positive value rather than zero keeps the
        gradient of the power law finite when :math:`n < 1`.

    Notes
    -----
    The model predicts a response in these steps:

    1. The pRF tuning model predicts a tuning profile for the stimulus grid.
    2. The encoding model encodes the tuning profile with the stimulus design, giving the linear response
       :math:`x(t)` that the reference writes as :math:`I(X, Y, t) \cdot RF(X, Y)`.
    3. :math:`x(t)` is convolved with each channel, giving :math:`r_i(t) = h_i(t) * x(t)` for :math:`i = 1, 2, 3`.
    4. Each channel response is rectified and compressed as :math:`p_i(t) = \max(r_i(t), \epsilon)^n`, where
       :math:`\epsilon` is ``min_response`` and the reference constrains :math:`0.1 \leq n \leq 1`.
    5. The channels are weighted, convolved with the impulse response :math:`h` (optional), and summed as
       :math:`\beta_s (p_1 * h) + \beta_t ((p_2 + p_3) * h)`.
    6. The scaling model scales the response (optional).
    7. The regressors model adds a linear combination of regressors (optional).

    Here :math:`n`, :math:`\beta_s`, and :math:`\beta_t` are ``n``, ``amplitude_sustained``, and
    ``amplitude_transient``. ``time_to_peak`` is shared by both channel models, so it appears once in
    :attr:`parameter_names`, matching the reference where the temporal and compression parameters are identical
    across channels.

    References
    ----------
    .. [1] Kim, I., Kupers, E. R., Lerma-Usabiaga, G., & Grill-Spector, K. (2024). Characterizing spatiotemporal
        population receptive fields in human visual cortex with fMRI. *The Journal of Neuroscience*, 44(2),
        e0803232023. https://doi.org/10.1523/JNEUROSCI.0803-23.2023

    """

    _additional_parameter_names = ("n", "amplitude_sustained", "amplitude_transient")

    def __init__(  # noqa: PLR0913 (too many arguments)
        self,
        prf_model: BaseTuning,
        encoding_model: BaseStimulusEncoder | type[BaseStimulusEncoder] = PRFStimulusEncoder,
        sustained_model: BaseImpulse | type[BaseImpulse] = SustainedImpulse,
        transient_model: BaseImpulse | type[BaseImpulse] = TransientImpulse,
        impulse_model: BaseImpulse | type[BaseImpulse] | None = DerivativeTwoGammaImpulse,
        scaling_model: BaseScaling | type[BaseScaling] | None = Baseline,
        regressors_model: BaseRegressors | list[BaseRegressors] | None = None,
        min_response: float = 1e-10,
    ):
        if encoding_model is not None and isinstance(encoding_model, type):
            encoding_model = encoding_model()

        if isinstance(sustained_model, type):
            sustained_model = sustained_model()

        if isinstance(transient_model, type):
            transient_model = transient_model()

        if impulse_model is not None and isinstance(impulse_model, type):
            impulse_model = impulse_model()

        if scaling_model is not None and isinstance(scaling_model, type):
            scaling_model = scaling_model()

        regressors_model = _normalize_regressors_model(regressors_model)

        _check_channel_models(sustained_model, transient_model)
        _check_channel_resolution(sustained_model, transient_model, impulse_model)

        self.min_response = min_response

        super().__init__(
            prf_model=prf_model,
            encoding_model=encoding_model,
            sustained_model=sustained_model,
            transient_model=transient_model,
            impulse_model=impulse_model,
            scaling_model=scaling_model,
            regressors_model=regressors_model,
        )

    def _rectify_and_compress(self, response: Tensor, exponent: Tensor) -> Tensor:
        """Rectify a channel response and apply the compressive power law.

        The rectifier floors at :attr:`min_response` rather than zero so that the gradient of the power law
        stays finite for ``n < 1``, matching :class:`~prfmodel.models.compression.CompressiveEncoder`.

        """
        return ops.power(ops.maximum(response, self.min_response), exponent)

    @doc
    def call(
        self,
        stimulus: PRFStimulusTensors,
        parameters: TensorFrame,
        regressors: TensorFrame | None = None,
    ) -> Tensor:
        """
        Predict the compressive spatiotemporal model response to a stimulus.

        Parameters
        ----------
        %(stimulus_prf_tensors)s
        %(parameters_tensors)s
        %(regressors_tensors)s

        Returns
        -------
        %(predicted_response_2d)s

        """
        dtype = parameters.dtype

        # Spatial stage: pRF response encoded with the stimulus design
        prf_model = cast("BaseTuning", self.models["prf_model"])
        response = prf_model.call(stimulus, parameters)
        encoding_model = cast("BaseStimulusEncoder", self.models["encoding_model"])
        response = encoding_model.call(stimulus, response, parameters)

        # Temporal stage: one convolution per channel. The off-transient is the negated on-transient.
        sustained_model = cast("BaseImpulse", self.models["sustained_model"]).at_resolution(stimulus.frame_duration)
        transient_model = cast("BaseImpulse", self.models["transient_model"]).at_resolution(stimulus.frame_duration)

        response_sustained = convolve_prf_impulse_response(response, sustained_model.call(parameters), dtype=dtype)
        response_transient = convolve_prf_impulse_response(response, transient_model.call(parameters), dtype=dtype)

        # Nonlinear stage
        n = parameters[["n"]]
        sustained = self._rectify_and_compress(response_sustained, n)
        transient_on = self._rectify_and_compress(response_transient, n)
        transient_off = self._rectify_and_compress(-response_transient, n)

        # Weighted combination of the sustained and transient channels, each convolved with the impulse response
        amplitude_sustained = parameters[["amplitude_sustained"]]
        amplitude_transient = parameters[["amplitude_transient"]]

        sustained = amplitude_sustained * sustained
        transient = amplitude_transient * (transient_on + transient_off)

        if self.models["impulse_model"] is not None:
            impulse_model = cast("BaseImpulse", self.models["impulse_model"]).at_resolution(stimulus.frame_duration)
            impulse_response = impulse_model.call(parameters)

            sustained = convolve_prf_impulse_response(sustained, impulse_response, dtype=dtype)
            transient = convolve_prf_impulse_response(transient, impulse_response, dtype=dtype)

        response = sustained + transient

        if self.models["scaling_model"] is not None:
            scaling_model = cast("BaseScaling", self.models["scaling_model"])
            response = scaling_model.call(response, parameters)

        if self.models["regressors_model"] is not None and regressors is not None:
            regressors_model = cast("BaseRegressors", self.models["regressors_model"])
            response = response + regressors_model.call(regressors, parameters)

        return response


def _check_channel_models(sustained_model: BaseImpulse | None, transient_model: BaseImpulse | None) -> None:
    """Raise if a temporal channel model is missing.

    The compressive spatiotemporal model is defined by its three channels, so omitting one has no meaning. A
    channel is silenced by setting its weight to zero, which keeps the model differentiable in that weight.

    """
    for name, model in (("sustained_model", sustained_model), ("transient_model", transient_model)):
        if model is None:
            msg = f"'{name}' is required; set its channel weight to zero to silence a channel instead"
            raise ValueError(msg)


def _check_channel_resolution(
    sustained_model: BaseImpulse,
    transient_model: BaseImpulse,
    impulse_model: BaseImpulse | None,
) -> None:
    """Warn if the channel models and the impulse model are sampled at different explicit resolutions.

    :func:`~prfmodel.impulse.convolve_prf_impulse_response` requires its inputs to be sampled at the same rate
    but does not check it, so a mismatch yields a silently wrong prediction rather than an error. This is a
    warning rather than an error because a deliberate mismatch is meaningful: a finer neural time axis than the
    measurement axis is exactly how the reference computes its channels.

    Submodels without an explicit resolution are skipped: they are sampled at the frame duration of the stimulus,
    which :meth:`~prfmodel.models.base.BaseCanonical.check_stimulus` compares against the explicit resolutions.

    """
    submodels = {"sustained_model": sustained_model, "transient_model": transient_model}

    if impulse_model is not None:
        submodels["impulse_model"] = impulse_model

    resolutions = {name: model.resolution for name, model in submodels.items() if model.resolution is not None}

    if len(set(resolutions.values())) > 1:
        msg = (
            f"Submodels are sampled at different resolutions ({resolutions}). They are convolved with one "
            f"another, so predictions are only meaningful when their time axes agree."
        )
        warnings.warn(message=msg, category=ResolutionMismatchWarning, stacklevel=3)
