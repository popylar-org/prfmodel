"""Compare the results of two benchmark runs, e.g. of the ``main`` branch (base) and of a pull request (head).

Both files are JSON results written with ``--output`` by a benchmark script in this folder. Every metric has a kind,
which sets how a worse value in the head run is treated:

- ``accuracy`` (e.g. the error of the recovered pRF centers): the runs use the same random seed, so the values differ
  only if the code changed what is computed. A change for the worse beyond ``--accuracy-tolerance`` (relative) and
  ``--accuracy-atol`` (absolute) is an error and makes this script exit with status 1.
- ``time`` and ``memory``: these vary between runs even on the same machine, so an increase beyond
  ``--time-tolerance`` or ``--memory-tolerance`` (relative, and at least ``--time-min-diff`` seconds or
  ``--memory-min-diff`` MB) is only a warning, unless ``--fail-on-time`` or ``--fail-on-memory`` is given.
- ``info``: reported, never checked.

The comparison is written as a Markdown table to standard output, and appended to the file given with ``--summary``
(e.g. the job summary of a GitHub workflow). With ``--github``, errors and warnings are also written as GitHub Actions
annotations, which show on the pull request.

Examples::

    python benchmarks/compare.py base.json head.json
    python benchmarks/compare.py base.json head.json --github --summary "$GITHUB_STEP_SUMMARY"

"""

import argparse
import json
import math
import sys
from pathlib import Path

SUPPORTED_SCHEMA_VERSIONS = (1,)

# Status of a metric, in order of severity
OK, IMPROVED, WARNING, ERROR = "ok", "improved", "warning", "error"
STATUS_ICONS = {OK: "", IMPROVED: ":green_circle:", WARNING: ":warning:", ERROR: ":x:"}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", type=Path, help="JSON results of the reference run (e.g. main)")
    parser.add_argument("head", type=Path, help="JSON results of the run to check (e.g. the pull request)")
    parser.add_argument("--time-tolerance", type=float, default=0.25, help="allowed relative increase of time")
    parser.add_argument("--time-min-diff", type=float, default=0.1, help="smallest time increase (s) to report")
    parser.add_argument("--memory-tolerance", type=float, default=0.25, help="allowed relative increase of memory")
    parser.add_argument("--memory-min-diff", type=float, default=50.0, help="smallest memory increase (MB) to report")
    parser.add_argument("--accuracy-tolerance", type=float, default=0.02, help="allowed relative worsening")
    parser.add_argument("--accuracy-atol", type=float, default=1e-4, help="allowed absolute worsening")
    parser.add_argument("--fail-on-time", action="store_true", help="treat a slowdown as an error")
    parser.add_argument("--fail-on-memory", action="store_true", help="treat a memory increase as an error")
    parser.add_argument("--github", action="store_true", help="also write GitHub Actions annotations")
    parser.add_argument("--summary", type=Path, help="also append the Markdown report to this file")
    return parser.parse_args()


def _load(path: Path) -> dict:
    results = json.loads(path.read_text())
    version = results.get("schema_version")
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        msg = f"{path}: unsupported schema version {version!r}"
        raise SystemExit(msg)
    return results


def _worse_by(base: float, head: float, better: str) -> float:
    """Return how much worse head is than base (negative if it is better)."""
    return head - base if better == "lower" else base - head


def _status(metric: dict, base: float, head: float, args: argparse.Namespace) -> str:
    """Return the status of a metric that is in both runs."""
    kind = metric["kind"]
    if kind == "info":
        return OK

    if not (math.isfinite(base) and math.isfinite(head)):
        # A value that becomes undefined is always a problem; one that stays undefined (e.g. no memory measurement on
        # this platform) is not
        if math.isfinite(base) and not math.isfinite(head):
            return ERROR if kind == "accuracy" else WARNING
        return OK

    # The relative tolerance, the smallest absolute difference that counts, and whether getting worse is an error
    tolerance, min_diff, fail = {
        "accuracy": (args.accuracy_tolerance, args.accuracy_atol, True),
        "time": (args.time_tolerance, args.time_min_diff, args.fail_on_time),
        "memory": (args.memory_tolerance, args.memory_min_diff, args.fail_on_memory),
    }[kind]

    diff = _worse_by(base, head, metric["better"])
    allowed = max(min_diff, tolerance * abs(base))
    if diff > allowed:
        return ERROR if fail else WARNING
    return IMPROVED if -diff > allowed else OK


def _format_value(value: float, unit: str) -> str:
    if not math.isfinite(value):
        return "n/a"
    if unit == "s":
        return f"{value:.3f} s"
    if unit == "MB":
        return f"{value:.0f} MB"
    if float(value).is_integer():
        return f"{int(value)}"
    return f"{value:.4g}"


def _format_change(base: float, head: float) -> str:
    if not (math.isfinite(base) and math.isfinite(head)):
        return ""
    if base == 0:
        return "" if head == 0 else f"{head - base:+.4g}"
    return f"{100 * (head - base) / abs(base):+.1f}%"


def _settings_line(results: dict) -> str:
    env, settings = results["environment"], results["settings"]
    parts = [f"backend={env['backend']}"] + [f"{name}={value}" for name, value in settings.items()]
    return " ".join(parts)


def main() -> None:
    """Compare two result files, print a Markdown report and exit with 1 if any check failed."""
    args = _parse_args()
    base, head = _load(args.base), _load(args.head)

    lines = [f"## Benchmark: {head.get('benchmark', 'unknown')}", ""]

    if base["settings"] != head["settings"] or base.get("benchmark") != head.get("benchmark"):
        lines += [
            ":warning: The two runs used different settings, so the comparison may not be meaningful.",
            "",
            f"- base: `{_settings_line(base)}`",
            f"- head: `{_settings_line(head)}`",
            "",
        ]
    else:
        lines += [f"Settings: `{_settings_line(head)}`", ""]

    lines += [
        "| metric | kind | base | head | change | |",
        "|---|---|---:|---:|---:|---|",
    ]

    base_values = {metric["name"]: metric["value"] for metric in base["metrics"]}
    statuses = []
    for metric in head["metrics"]:
        name, head_value = metric["name"], float(metric["value"])
        if name not in base_values:
            lines.append(f"| {name} | {metric['kind']} | | {_format_value(head_value, metric['unit'])} | new | |")
            continue

        base_value = float(base_values[name])
        status = _status(metric, base_value, head_value, args)
        statuses.append((metric, status, base_value, head_value))
        lines.append(
            f"| {name} | {metric['kind']} | {_format_value(base_value, metric['unit'])} | "
            f"{_format_value(head_value, metric['unit'])} | {_format_change(base_value, head_value)} | "
            f"{STATUS_ICONS[status]} |",
        )

    errors = [entry for entry in statuses if entry[1] == ERROR]
    warnings = [entry for entry in statuses if entry[1] == WARNING]

    lines.append("")
    if errors:
        lines.append(f":x: {len(errors)} metric(s) got worse beyond the tolerance.")
    elif warnings:
        lines.append(f":warning: {len(warnings)} metric(s) got worse beyond the tolerance (warning only).")
    else:
        lines.append(":white_check_mark: No metric got worse beyond the tolerance.")
    lines.append(
        f"Tolerances: time +{100 * args.time_tolerance:.0f}% (at least {args.time_min_diff} s), memory "
        f"+{100 * args.memory_tolerance:.0f}% (at least {args.memory_min_diff:.0f} MB), accuracy "
        f"{100 * args.accuracy_tolerance:.0f}% (at least {args.accuracy_atol:g}).",
    )

    report = "\n".join(lines) + "\n"
    sys.stdout.write(report)
    if args.summary is not None:
        with args.summary.open("a") as summary:
            summary.write(report)

    if args.github:
        for metric, status, base_value, head_value in errors + warnings:
            level = "error" if status == ERROR else "warning"
            message = (
                f"{metric['name']} ({metric['kind']}): {_format_value(base_value, metric['unit'])} -> "
                f"{_format_value(head_value, metric['unit'])} ({_format_change(base_value, head_value)})"
            )
            sys.stdout.write(f"::{level} title=Benchmark regression::{message}\n")

    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
