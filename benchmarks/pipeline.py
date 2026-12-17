"""Benchmark the default modelling pipeline on simulated data: grid search, least squares and SGD.

This is the pipeline of the getting started guide: a :class:`~prfmodel.models.prf.Gaussian2DPRFModel` with the
default impulse and scaling models, fitted to responses to the example bar stimulus in three stages:

1. :class:`~prfmodel.fitters.GridFitter` searches ``mu_x``, ``mu_y`` and ``sigma`` on a grid from
   :func:`~prfmodel.fitters.grid_values_2d_prf`.
2. :class:`~prfmodel.fitters.LeastSquaresFitter` estimates ``amplitude`` and ``baseline``.
3. :class:`~prfmodel.fitters.SGDFitter` refines all parameters except ``weight_deriv``.

The grid and SGD fits use ``compile_step=True`` by default, as the example tutorials recommend; it makes SGD about
twice as fast. ``--no-compile`` benchmarks the uncompiled steps instead.

The data are predictions of pRFs with known parameters plus Gaussian noise, so the script measures both how fast and
how accurately the pipeline works. The pRF centers are drawn uniformly over the central part of the visual field
(up to ``0.8`` times half the extent of the stimulus), so that they lie inside the searched grid.

For every stage, the script reports:

- the time of the first run, which includes one-off costs such as tracing and compilation, and the median time of the
  ``--repeats`` runs after it;
- the median distance between the estimated and true pRF centers, the median relative error of the estimated pRF size
  and the median correlation between the predicted and the observed (noisy) time courses.

It also reports the increase in the peak resident set size (memory) of the process during the pipeline.

Two sizes are predefined with ``--size``: ``small`` takes about half a minute on a desktop computer (longer on a CI
runner) and is meant to detect regressions in pull requests; ``full`` is closer to a real dataset. Every setting can
also be changed on its own.

With ``--output``, the results are also written as JSON, which ``benchmarks/compare.py`` compares between two runs,
e.g. of the ``main`` branch and of a pull request. ``--src`` selects the folder from which prfmodel is imported, so that
this script can benchmark another version of the package.

Examples::

    uv run python benchmarks/pipeline.py
    uv run python benchmarks/pipeline.py --size full
    uv run python benchmarks/pipeline.py --units 500 --sgd-steps 500 --no-compile
    uv run python benchmarks/pipeline.py --src ../prfmodel-main/src --output main.json

"""

import argparse
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import environment_info
from _common import peak_rss_mb
from _common import setup_environment
from _common import time_call
from _common import write_json

# Version of the JSON layout, so that compare.py can refuse results it does not understand
SCHEMA_VERSION = 1

SIZES = {
    "small": {"units": 200, "num_mu": 11, "num_sigma": 10, "sgd_steps": 300, "repeats": 1},
    "full": {"units": 2000, "num_mu": 21, "num_sigma": 20, "sgd_steps": 1000, "repeats": 3},
}

STAGES = ("grid", "least_squares", "sgd")

# Values of the impulse and scaling parameters during the grid search. The correlation loss of the grid search ignores
# baseline and amplitude, so their values do not matter.
GRID_FIXED = {"weight_deriv": [-0.5], "baseline": [0.0], "amplitude": [1.0]}

# Largest eccentricity of the simulated pRFs, as a fraction of half the extent of the stimulus
MAX_ECCENTRICITY = 0.8


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", choices=tuple(SIZES), default="small", help="predefined settings (default: small)")
    parser.add_argument("--units", type=int, help="number of simulated pRFs")
    parser.add_argument("--num-mu", type=int, help="grid values of mu_x and of mu_y")
    parser.add_argument("--num-sigma", type=int, help="grid values of sigma")
    parser.add_argument("--sgd-steps", type=int, help="steps of the SGD fit")
    parser.add_argument("--repeats", type=int, help="timed runs of every stage after the first one")
    parser.add_argument("--grid-batch-size", type=int, default=100, help="grid candidates per batch")
    parser.add_argument("--noise", type=float, default=0.5, help="noise standard deviation relative to the signal's")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use compile_step=True for the grid and SGD fits (default: on)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--src", type=Path, help="folder to import prfmodel from (default: src/ of this repository)")
    parser.add_argument("--output", type=Path, help="also write the results as JSON to this file")
    args = parser.parse_args()

    for name, value in SIZES[args.size].items():
        if getattr(args, name) is None:
            setattr(args, name, value)

    return args


def _simulate(pm: SimpleNamespace, stimulus: object, args: argparse.Namespace) -> tuple[pd.DataFrame, np.ndarray]:
    """Draw pRFs with known parameters and return them with their noisy predicted time courses."""
    rng = np.random.default_rng(args.seed)

    # The grid stores y in grid[..., 0] (varying along rows) and x in grid[..., 1] (varying along columns)
    x_coords = stimulus.grid[0, :, 1]
    y_coords = stimulus.grid[:, 0, 0]
    half_extent = min(float(np.ptp(x_coords)), float(np.ptp(y_coords))) / 2.0
    center_x = (float(x_coords.max()) + float(x_coords.min())) / 2.0
    center_y = (float(y_coords.max()) + float(y_coords.min())) / 2.0

    # Uniform over the area of a disc
    ecc = MAX_ECCENTRICITY * half_extent * np.sqrt(rng.uniform(0.0, 1.0, args.units))
    angle = rng.uniform(-np.pi, np.pi, args.units)
    truth = pd.DataFrame(
        {
            "mu_x": center_x + ecc * np.cos(angle),
            "mu_y": center_y + ecc * np.sin(angle),
            "sigma": np.exp(rng.uniform(np.log(0.25), np.log(0.5 * half_extent), args.units)),
            "weight_deriv": np.full(args.units, GRID_FIXED["weight_deriv"][0]),
            "baseline": rng.normal(10.0, 1.0, args.units),
            "amplitude": rng.uniform(0.5, 2.0, args.units),
        },
    )

    model = pm.Gaussian2DPRFModel()
    signal = np.asarray(model(stimulus, truth, dtype=args.dtype))
    noise_sd = args.noise * signal.std(axis=1, keepdims=True)
    data = (signal + noise_sd * rng.standard_normal(signal.shape)).astype(args.dtype)

    return truth, data


def _correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the correlation between the rows of two arrays."""
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    denom = np.sqrt((a**2).sum(axis=1) * (b**2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(axis=1) / denom


def _accuracy(
    predict: Callable[[pd.DataFrame], np.ndarray],
    params: pd.DataFrame,
    truth: pd.DataFrame,
    data: np.ndarray,
) -> dict[str, float]:
    """Measure how well estimated parameters recover the true pRFs and predict the observed data."""
    center_error = np.hypot(params["mu_x"] - truth["mu_x"], params["mu_y"] - truth["mu_y"]).to_numpy()
    sigma_error = np.abs(params["sigma"].to_numpy() / truth["sigma"].to_numpy() - 1.0)
    corr = _correlation(predict(params).astype("float64"), data.astype("float64"))

    return {
        "center_error_median": float(np.nanmedian(center_error)),
        "sigma_rel_error_median": float(np.nanmedian(sigma_error)),
        "correlation_median": float(np.nanmedian(corr)),
        "failed_units": int(np.sum(~np.isfinite(corr))),
    }


def _run_pipeline(pm: SimpleNamespace, args: argparse.Namespace) -> tuple[dict, dict, dict]:
    """Run the three stages, timing each; return the times, the accuracies and the details of the run."""
    stimulus = pm.load_2d_prf_bar_stimulus()
    truth, data = _simulate(pm, stimulus, args)

    with warnings.catch_warnings():
        # The helper may warn about the alignment of the grid with the stimulus, which does not affect the benchmark
        warnings.simplefilter("ignore")
        grid_values = pm.grid_values_2d_prf(stimulus, num_mu=args.num_mu, mu_extent=1.0, num_sigma=args.num_sigma)
    grid_values = grid_values | GRID_FIXED
    num_candidates = int(np.prod([len(values) for values in grid_values.values()]))

    model = pm.Gaussian2DPRFModel()
    grid_fitter = pm.GridFitter(model=model, stimulus=stimulus, compile_step=args.compile, dtype=args.dtype)
    ls_fitter = pm.LeastSquaresFitter(model=model, stimulus=stimulus, dtype=args.dtype)
    sgd_fitter = pm.SGDFitter(model=model, stimulus=stimulus, compile_step=args.compile, dtype=args.dtype)

    # The output of every stage is the input of the next, so each stage keeps the result of its last run
    out: dict[str, pd.DataFrame] = {}

    def grid() -> None:
        _, out["grid"] = grid_fitter.fit(data, grid_values, batch_size=args.grid_batch_size)

    def least_squares() -> None:
        _, out["least_squares"] = ls_fitter.fit(
            data,
            parameters=out["grid"],
            slope_name="amplitude",
            intercept_name="baseline",
        )

    def sgd() -> None:
        _, out["sgd"] = sgd_fitter.fit(
            data,
            init_parameters=out["least_squares"],
            fixed_parameters=["weight_deriv"],
            num_steps=args.sgd_steps,
        )

    rss_before = peak_rss_mb()
    times = {name: time_call(work, args.repeats) for name, work in zip(STAGES, (grid, least_squares, sgd), strict=True)}
    extra_peak_mb = peak_rss_mb() - rss_before

    def predict(params: pd.DataFrame) -> np.ndarray:
        return np.asarray(model(stimulus, params, dtype=args.dtype))

    accuracy = {name: _accuracy(predict, out[name], truth, data) for name in STAGES}
    details = {"frames": int(data.shape[1]), "grid_candidates": num_candidates, "extra_peak_mb": extra_peak_mb}
    return times, accuracy, details


def _metrics(times: dict, accuracy: dict, details: dict) -> list[dict]:
    """Flatten the results into a list of metrics, each with the direction in which it is better."""

    def metric(name: str, kind: str, value: float, unit: str = "", better: str = "lower") -> dict:
        return {"name": name, "kind": kind, "unit": unit, "better": better, "value": value}

    metrics = []
    for stage in STAGES:
        metrics += [
            metric(f"{stage}/time", "time", times[stage]["median_s"], unit="s"),
            metric(f"{stage}/first_time", "info", times[stage]["first_s"], unit="s"),
            metric(f"{stage}/center_error", "accuracy", accuracy[stage]["center_error_median"]),
            metric(f"{stage}/sigma_rel_error", "accuracy", accuracy[stage]["sigma_rel_error_median"]),
            metric(f"{stage}/correlation", "accuracy", accuracy[stage]["correlation_median"], better="higher"),
            metric(f"{stage}/failed_units", "accuracy", accuracy[stage]["failed_units"]),
        ]

    total = sum(times[stage]["median_s"] for stage in STAGES)
    metrics += [
        metric("total/time", "time", total, unit="s"),
        metric("total/extra_peak_memory", "memory", details["extra_peak_mb"], unit="MB"),
    ]
    return metrics


def _print_table(results: dict) -> None:
    """Write the settings and results as an aligned table to standard output."""
    env, settings = results["environment"], results["settings"]
    lines = [
        (
            f"backend={env['backend']} units={settings['units']} frames={settings['frames']} "
            f"grid candidates={settings['grid_candidates']} sgd steps={settings['sgd_steps']} "
            f"noise={settings['noise']} dtype={settings['dtype']} compile={settings['compile']}"
        ),
        f"prfmodel imported from {env['prfmodel_path']}",
        "",
    ]

    values = {metric["name"]: metric["value"] for metric in results["metrics"]}
    header = (
        f"{'stage':<14} {'first (s)':>10} {'median (s)':>11} {'center err':>11} {'sigma err %':>12} {'median r':>9}"
    )
    lines += [header, "-" * len(header)]
    for stage in STAGES:
        lines.append(
            f"{stage:<14} {values[f'{stage}/first_time']:>10.3f} {values[f'{stage}/time']:>11.3f} "
            f"{values[f'{stage}/center_error']:>11.4f} {100 * values[f'{stage}/sigma_rel_error']:>12.2f} "
            f"{values[f'{stage}/correlation']:>9.4f}",
        )
    lines += [
        "-" * len(header),
        f"{'total':<14} {'':>10} {values['total/time']:>11.3f}",
        "",
        f"extra peak memory: {values['total/extra_peak_memory']:.0f} MB",
    ]
    failed = {stage: values[f"{stage}/failed_units"] for stage in STAGES if values[f"{stage}/failed_units"]}
    if failed:
        lines.append(f"units without a finite prediction: {failed}")

    sys.stdout.write("\n".join(lines) + "\n")


def main() -> None:
    """Run the pipeline benchmark and report the results."""
    args = _parse_args()
    src_dir = setup_environment(args.src)

    from prfmodel.examples import load_2d_prf_bar_stimulus  # noqa: PLC0415 (after the environment is set up)
    from prfmodel.fitters import GridFitter  # noqa: PLC0415 (after the environment is set up)
    from prfmodel.fitters import LeastSquaresFitter  # noqa: PLC0415 (after the environment is set up)
    from prfmodel.fitters import SGDFitter  # noqa: PLC0415 (after the environment is set up)
    from prfmodel.fitters import grid_values_2d_prf  # noqa: PLC0415 (after the environment is set up)
    from prfmodel.models.prf import Gaussian2DPRFModel  # noqa: PLC0415 (after the environment is set up)

    pm = SimpleNamespace(
        load_2d_prf_bar_stimulus=load_2d_prf_bar_stimulus,
        GridFitter=GridFitter,
        LeastSquaresFitter=LeastSquaresFitter,
        SGDFitter=SGDFitter,
        grid_values_2d_prf=grid_values_2d_prf,
        Gaussian2DPRFModel=Gaussian2DPRFModel,
    )

    times, accuracy, details = _run_pipeline(pm, args)

    results = {
        "schema_version": SCHEMA_VERSION,
        "benchmark": "pipeline",
        "environment": environment_info(src_dir),
        "settings": {
            "size": args.size,
            "units": args.units,
            "frames": details["frames"],
            "num_mu": args.num_mu,
            "num_sigma": args.num_sigma,
            "grid_candidates": details["grid_candidates"],
            "grid_batch_size": args.grid_batch_size,
            "sgd_steps": args.sgd_steps,
            "repeats": args.repeats,
            "noise": args.noise,
            "dtype": args.dtype,
            "compile": args.compile,
            "seed": args.seed,
        },
        "metrics": _metrics(times, accuracy, details),
    }

    _print_table(results)
    write_json(results, args.output)


if __name__ == "__main__":
    main()
