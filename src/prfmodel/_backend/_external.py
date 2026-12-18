"""Backend-specific imports.

Imports functions and classes that are not implemented in Keras but in all backends.

"""

import keras

match keras.backend.backend():
    case "tensorflow":
        from tensorflow.math import bessel_i0e as i0e
        from tensorflow.math import lgamma as gammaln
    case "torch":
        from torch.special import gammaln  # type: ignore[no-redef]
        from torch.special import i0e  # type: ignore[no-redef]
    case "jax":
        from jax.scipy.special import gammaln  # type: ignore[no-redef]  # noqa: F401 (unused import)
        from jax.scipy.special import i0e  # type: ignore[no-redef]  # noqa: F401 (unused import)
    case other:
        msg = f"Backend '{other}' is not supported."
        raise ValueError(msg)
