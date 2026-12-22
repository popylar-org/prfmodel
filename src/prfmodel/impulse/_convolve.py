"""Convolution functions."""

from typing import cast
from keras import ops
from prfmodel._docstring import doc
from prfmodel.exceptions import ShapeMismatchError
from prfmodel.typing import Tensor
from prfmodel.typing import TensorLike
from prfmodel.utils import get_dtype


def _pad_response(response: Tensor, pad_len: int) -> Tensor:
    padding = ops.tile(response[:, :1], (1, pad_len))
    return ops.concatenate([padding, response], axis=1)


def _prepare_prf_impulse_response(prf_response: Tensor, impulse_response: Tensor) -> tuple[Tensor, Tensor]:
    # Flip impulse response on time axis
    impulse_response_flipped = ops.flip(impulse_response, axis=1)
    # We pad the pRF response signal on the left side by repeating the first response value
    # This ensures that, during the convolution, the impulse response starts at every frame of the pRF response
    # and the output shape is the same as the pRF response shape
    pad_len = impulse_response.shape[1] - 1
    prf_response_padded = _pad_response(prf_response, pad_len)

    # Transpose to meet shape requirements of depthwise convolution
    prf_response_transposed = ops.expand_dims(  # shape (1, num_frames, num_units)
        ops.transpose(prf_response_padded),
        0,
    )
    # Transpose to meet shape requirements of depthwise convolution. Only the time axis is flipped,
    # which happened above: flipping here as well would reverse `num_units`, pairing each unit's
    # response with another unit's impulse response.
    impulse_response_transposed = ops.expand_dims(  # shape (num_frames, num_units, 1)
        ops.transpose(impulse_response_flipped),
        -1,
    )

    return prf_response_transposed, impulse_response_transposed


@doc
def convolve_prf_impulse_response(
    prf_response: TensorLike,
    impulse_response: TensorLike,
    dtype: str | None = None,
) -> Tensor:
    """
    Convolve the encoded response from a population receptive field model with an impulse response.

    Both responses should be sampled at the same rate, must have the same number of units
    but can have different numbers of frames.

    Parameters
    ----------
    prf_response : :data:`prfmodel.typing.TensorLike`
        Encoded population receptive field model response. Must have shape (num_units, num_response_frames).
    impulse_response : :data:`prfmodel.typing.TensorLike`
        Impulse response. Must have shape (num_units, num_impulse_frames).
    %(dtype)s

    Returns
    -------
    :data:`prfmodel.typing.Tensor`
        Convolved response with shape (num_units, num_response_frames).

    Notes
    -----
    Before convolving both responses, the `prf_response` is padded on the left side in the
    `num_frames` dimension by repeating the first value of each unit. This ensures that the output of the convolution
    has the same shape as `prf_response` and the `impulse_response` starts at every frame of the `prf_response`.
    See :doc:`Important details </important_details>`.

    Raises
    ------
    ShapeMismatchError
        If `prf_response` and `impulse_response` have unit (first) dimensions with different sizes.

    Examples
    --------
    >>> import numpy as np
    >>> num_units, num_frames, hrf_len = 3, 20, 10
    >>> prf_response = np.ones((num_units, num_frames))
    >>> impulse_response = np.zeros((num_units, hrf_len))
    >>> impulse_response[:, 0] = 1.0  # identity impulse
    >>> result = convolve_prf_impulse_response(prf_response, impulse_response)
    >>> print(result.shape)
    (3, 20)

    """
    dtype = get_dtype(dtype)
    prf_response = cast("Tensor", ops.convert_to_tensor(prf_response, dtype=dtype))
    impulse_response = cast("Tensor", ops.convert_to_tensor(impulse_response, dtype=dtype))

    if prf_response.shape[0] != impulse_response.shape[0]:
        raise ShapeMismatchError("prf_response", prf_response.shape, "impulse_response", impulse_response.shape)  # noqa: EM101 (exception literal)

    # Flip, pad, and transpose responses
    prf_response_transposed, impulse_response_transposed = _prepare_prf_impulse_response(
        prf_response,
        impulse_response,
    )

    # We perform 1D depthwise convolution
    response_conv = ops.depthwise_conv(
        prf_response_transposed,
        impulse_response_transposed,  # Already flipped on the time axis by the call above
        padding="valid",
    )

    # Transpose back and remove first dummy dimension: (num_units, num_frames)
    return ops.transpose(response_conv[0, :, :])
