"""Helpers to create string representations of objects from their constructor arguments."""

import inspect
from typing import Any
import keras


def _format_value(value: Any) -> str:  # noqa: ANN401 (values can be of any type)
    """Format a constructor argument value for a string representation."""
    from prfmodel.stimuli import Stimulus  # noqa: PLC0415 (local import avoids a circular dependency)

    # Show the array shapes of a stimulus instead of all its values
    if isinstance(value, Stimulus):
        return str(value)

    # Keras optimizers have no informative representation and a long configuration, so only the learning rate is shown
    if isinstance(value, keras.optimizers.Optimizer):
        learning_rate = value.get_config().get("learning_rate")
        args = f"learning_rate={learning_rate!r}" if isinstance(learning_rate, (int, float)) else "..."
        return f"{type(value).__name__}({args})"

    # Keras losses have no informative representation, so their configuration is shown, unless a class outside Keras
    # (e.g., 'CorrelationLoss') defines its own
    repr_module = getattr(type(value).__repr__, "__module__", None) or "builtins"
    if isinstance(value, keras.losses.Loss) and repr_module.split(".")[0] in ("builtins", "keras"):
        args = ", ".join(f"{key}={val!r}" for key, val in value.get_config().items())
        return f"{type(value).__name__}({args})"

    # Show functions by their name instead of their memory address
    if inspect.isroutine(value):
        name = getattr(value, "__qualname__", None) or getattr(value, "__name__", None)
        return str(name) if name is not None else repr(value)

    return repr(value)


def _summarize_value(value: Any) -> str:  # noqa: ANN401 (values can be of any type)
    """Summarize an array or list by its shape or length instead of showing all its values."""
    shape = getattr(value, "shape", None)

    if shape is not None:
        return f"array[{', '.join(str(s) for s in shape)}]"

    if isinstance(value, (list, tuple)):
        return f"list[{len(value)}]"

    return _format_value(value)


def format_history_repr(obj: object, **attributes: dict | list | None) -> str:
    """Create a string representation of a fitting history that summarizes its metrics.

    Each attribute is shown by its name. A dictionary is shown with the shape (for arrays) or length (for lists) of
    each value, e.g., ``GridHistory(history={'loss': array[100]})``. A list is shown with its length.

    """
    args = []

    for name, value in attributes.items():
        if isinstance(value, dict):
            items = ", ".join(f"{key!r}: {_summarize_value(val)}" for key, val in value.items())
            args.append(f"{name}={{{items}}}")
        else:
            args.append(f"{name}={_summarize_value(value)}")

    return f"{type(obj).__name__}({', '.join(args)})"


def format_repr(obj: object, **overrides: Any) -> str:  # noqa: ANN401 (values can be of any type)
    """Create a string representation of an object from the arguments of its constructor.

    The value of each constructor argument is looked up in this order: ``overrides``, the submodels of a composite
    model, a public attribute with the same name, and a private attribute with a leading underscore. Arguments whose
    value cannot be found are left out. Classes that store an argument differently can pass its value in
    ``overrides``.

    Most values are shown with their own representation. Stimuli are shown with the shapes of their arrays, functions
    with their names, and Keras optimizers and losses with their configuration, so the representation stays short.

    """
    try:
        # Use the signature of '__init__' instead of the class: some classes (e.g., Keras models) define '__new__' with
        # a generic signature that would take precedence
        params = list(inspect.signature(type(obj).__init__).parameters.values())[1:]  # Skip 'self'
    except (TypeError, ValueError):
        return f"{type(obj).__name__}()"

    submodels = getattr(obj, "_models", None) or {}
    args = []

    for param in params:
        name = param.name

        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue

        if name in overrides:
            value = overrides[name]
        elif name in submodels:
            value = submodels[name]
        elif hasattr(obj, name):
            value = getattr(obj, name)
        elif hasattr(obj, f"_{name}"):
            value = getattr(obj, f"_{name}")
        else:
            continue

        # A method with the same name as an argument is not the argument's value
        if inspect.ismethod(value):
            continue

        args.append(f"{name}={_format_value(value)}")

    return f"{type(obj).__name__}({', '.join(args)})"
