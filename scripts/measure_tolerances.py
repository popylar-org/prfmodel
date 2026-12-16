"""Pytest plugin that records the actual error of every tolerance assertion in the test suite.

It wraps `np.testing.assert_allclose`, `np.isclose`, and `np.allclose`, so the existing tests are measured without
editing them. Only calls made directly from a file under `tests/` are recorded, which excludes calls that NumPy, pandas,
or prfmodel make internally. Assertions that fail are recorded as well, because the error is computed before the
original function runs.

Usage, from the repository root (`python -m pytest` puts the root on `sys.path`, so `scripts` is importable as a
namespace package; the plain `pytest` command does not):

    MEASURE_OUT=errors_torch.csv KERAS_BACKEND=torch python -m pytest -p scripts.measure_tolerances tests/...

With the JAX backend, also set `JAX_ENABLE_X64=true`, otherwise float64 is silently computed in float32.

To decide how strict a tolerance can be, compare `max_rel` (or `max_rel_to_peak` for values that cross zero) of the
float64 rows with float32 precision (~1e-7) and float64 precision (~1e-16). The `dtype` column is the dtype of the
array passed to the assertion, not the precision it was computed in (e.g., a pandas column is float64 even if the fit
ran in float32).

Columns of the CSV and the summary:

    where            file:line of the assertion
    dtype            dtype of the actual values before conversion (shows whether a "float64" result is float64)
    rtol, atol       the tolerance the assertion used (defaults filled in)
    max_abs          max |actual - desired|
    max_rel          max |actual - desired| / |desired| over nonzero desired values
    max_rel_to_peak  max_abs / max |desired|, the peak-scaled error used in tests/reference/test_precision.py
    budget_used      max |actual - desired| / (atol + rtol * |desired|); > 1 means the assertion fails

"""

import csv
import os
import sys
from pathlib import Path
import keras
import numpy as np
import pytest

_records: list[dict] = []
_state = {"test": None, "active": False}

_orig_assert_allclose = np.testing.assert_allclose
_orig_isclose = np.isclose
_orig_allclose = np.allclose


def _caller_in_tests(depth: int) -> str | None:
    frame = sys._getframe(depth)  # noqa: SLF001
    path = frame.f_code.co_filename
    if f"{os.sep}tests{os.sep}" not in path:
        return None
    return f"{os.path.relpath(path)}:{frame.f_lineno}"


def _to_numpy(x: object) -> np.ndarray:
    if hasattr(x, "detach"):  # torch tensor
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _record(kind: str, where: str, actual: object, desired: object, rtol: float, atol: float) -> None:  # noqa: PLR0913 (too many arguments in function definition)
    try:
        a = _to_numpy(actual)
        dtype = str(a.dtype)
        a = a.astype(np.float64)
        d = _to_numpy(desired).astype(np.float64)
        a, d = np.broadcast_arrays(a, d)
        finite = np.isfinite(a) & np.isfinite(d)
        a, d = a[finite], d[finite]
        if a.size == 0:
            return
        err = np.abs(a - d)
        nonzero = d != 0
        budget = atol + rtol * np.abs(d)
        peak = float(np.max(np.abs(d)))
        _records.append(
            {
                "test": _state["test"],
                "where": where,
                "kind": kind,
                "dtype": dtype,
                "rtol": rtol,
                "atol": atol,
                "max_abs": float(err.max()),
                "max_rel": float(np.max(err[nonzero] / np.abs(d[nonzero]))) if nonzero.any() else float("nan"),
                "max_rel_to_peak": float(err.max() / peak) if peak else float("nan"),
                "budget_used": float(np.max(np.where(budget > 0, err / np.where(budget > 0, budget, 1), np.inf * err)))
                if err.max() > 0
                else 0.0,
            },
        )
    except Exception:  # noqa: BLE001, S110 (never let measuring break a test)
        pass


def _wrap(kind: str, original: callable, default_rtol: float, default_atol: float) -> callable:
    def wrapper(actual, desired, rtol=default_rtol, atol=default_atol, *args, **kwargs):  # noqa: ANN001, ANN002, ANN202
        if not _state["active"]:
            where = _caller_in_tests(2)
            if where is not None:
                _record(kind, where, actual, desired, rtol, atol)
        # Calls nested inside the original (e.g. allclose -> isclose) are not recorded again
        previous, _state["active"] = _state["active"], True
        try:
            return original(actual, desired, rtol, atol, *args, **kwargs)
        finally:
            _state["active"] = previous

    return wrapper


def pytest_configure(config: pytest.Config) -> None:  # noqa: ARG001
    """Replace the NumPy comparison functions with wrappers that record the errors, before any test runs."""
    np.testing.assert_allclose = _wrap("assert_allclose", _orig_assert_allclose, 1e-7, 0.0)
    np.isclose = _wrap("isclose", _orig_isclose, 1e-5, 1e-8)
    np.allclose = _wrap("allclose", _orig_allclose, 1e-5, 1e-8)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: pytest.Item):  # noqa: ANN201
    """Remember which test is running, so that its records can be attributed to it."""
    _state["test"] = item.nodeid
    yield
    _state["test"] = None


def pytest_sessionfinish(session: pytest.Session) -> None:  # noqa: ARG001
    """Write all records to the CSV file given by `MEASURE_OUT`."""
    out = Path(os.environ.get("MEASURE_OUT", "tolerance_errors.csv"))
    if not _records:
        return
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(_records[0]))
        writer.writeheader()
        writer.writerows(_records)


def pytest_terminal_summary(terminalreporter) -> None:  # noqa: ANN001
    """Print the worst record of each assertion and dtype."""
    tr = terminalreporter
    tr.section(f"measured errors (backend={keras.backend.backend()}, keras={keras.__version__})")
    worst: dict[tuple[str, str], dict] = {}
    for r in _records:
        key = (r["where"], r["dtype"])
        if key not in worst or r["max_rel_to_peak"] > worst[key]["max_rel_to_peak"]:
            worst[key] = r
    tr.write_line(f"{'where':<52} {'dtype':<8} {'rtol':>8} {'atol':>8} {'max_rel':>9} {'rel_peak':>9} {'budget':>8}")
    for (where, dtype), r in sorted(worst.items()):
        tr.write_line(
            f"{where:<52} {dtype:<8} {r['rtol']:>8.0e} {r['atol']:>8.0e} "
            f"{r['max_rel']:>9.1e} {r['max_rel_to_peak']:>9.1e} {r['budget_used']:>8.2g}",
        )
    tr.write_line(f"full records: {os.environ.get('MEASURE_OUT', 'tolerance_errors.csv')}")
