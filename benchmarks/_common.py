"""Helpers shared by the benchmark scripts in this folder.

Every benchmark imports prfmodel from a source folder (by default ``src/`` of this repository) ahead of any installed
copy, so that it measures the checked-out code. The source folder can be changed with ``--src``, which lets the same
benchmark script measure another version of the package, e.g. the ``main`` branch checked out elsewhere.

GPUs are hidden, so everything runs on the CPU, and progress bars and TensorFlow's start-up logs are silenced. The Keras
backend is chosen as usual: the ``KERAS_BACKEND`` environment variable if set, else the ``"backend"`` entry in
``~/.keras/keras.json``, else TensorFlow.

"""

import json
import os
import platform
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

# The repository's source folder, from which prfmodel is imported by default
REPO_SRC_DIR = Path(__file__).resolve().parents[1] / "src"

# Environment variables that hide GPUs from every backend and silence progress bars and logs
QUIET_CPU_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "JAX_PLATFORMS": "cpu",
    "TQDM_DISABLE": "1",
    "TF_CPP_MIN_LOG_LEVEL": "2",
}


def setup_environment(src_dir: Path | str | None = None) -> Path:
    """Hide GPUs, silence progress bars and logs, and import prfmodel from a source folder.

    Must be called before Keras or prfmodel is imported, as importing them loads the backend.

    Parameters
    ----------
    src_dir : Path or str, optional
        Folder that contains the ``prfmodel`` package. Defaults to the ``src/`` folder of this repository.

    Returns
    -------
    Path
        The source folder that was put first on the import path.

    """
    for name, value in QUIET_CPU_ENV.items():
        os.environ.setdefault(name, value)

    src_dir = Path(src_dir).resolve() if src_dir is not None else REPO_SRC_DIR
    if not (src_dir / "prfmodel").is_dir():
        msg = f"No prfmodel package in {src_dir}"
        raise SystemExit(msg)

    if str(src_dir) in sys.path:
        sys.path.remove(str(src_dir))
    sys.path.insert(0, str(src_dir))
    return src_dir


def quiet_cpu_env() -> dict[str, str]:
    """Return a copy of the environment for a child process, with GPUs hidden and logs silenced."""
    env = dict(os.environ)
    for name, value in QUIET_CPU_ENV.items():
        env.setdefault(name, value)
    return env


def peak_rss_mb() -> float:
    """Return the peak resident set size of this process so far, in MB, or NaN where it cannot be measured."""
    try:
        import resource  # noqa: PLC0415 (not available on Windows)
    except ImportError:
        return float("nan")

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes, macOS bytes
    return peak / 1024**2 if platform.system() == "Darwin" else peak / 1024


def time_call(work: Callable[[], object], repeats: int) -> dict[str, float]:
    """Time a function: once to include one-off costs (tracing, compilation), then ``repeats`` more times.

    Parameters
    ----------
    work : Callable
        Function without arguments to time. It must wait for its result, e.g. by converting it to NumPy, as some
        backends run asynchronously.
    repeats : int
        Number of timed runs after the first one. With zero, the median is the time of the first run.

    Returns
    -------
    dict
        The time of the first run (``first_s``) and the median of the other runs (``median_s``), in seconds.

    """
    start = time.perf_counter()
    work()
    first = time.perf_counter() - start

    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        work()
        times.append(time.perf_counter() - start)

    return {"first_s": first, "median_s": statistics.median(times) if times else first}


def environment_info(src_dir: Path) -> dict[str, str]:
    """Return the backend, versions and platform, to store with the results. Imports Keras and prfmodel."""
    import keras  # noqa: PLC0415 (after the environment is set up)
    import numpy as np  # noqa: PLC0415 (only needed here)
    import prfmodel  # noqa: PLC0415 (after the environment is set up)

    return {
        "backend": keras.backend.backend(),
        "keras": keras.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "prfmodel_path": str(Path(prfmodel.__file__).parent),
        "src_dir": str(src_dir),
    }


def write_json(results: dict, path: Path | str | None) -> None:
    """Write results as JSON to a file, or do nothing if no path is given."""
    if path is None:
        return
    Path(path).write_text(json.dumps(results, indent=2) + "\n")
