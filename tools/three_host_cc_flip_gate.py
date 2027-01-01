"""Decide whether to replace process-name-dependent auto CC with sm_86.

Supply one observation for each host, workload, mode and thermal state.
The 36 rows can arrive in any order. This offline gate performs no device
probing, file I/O or configuration changes.

    from tools.three_host_cc_flip_gate import evaluate_default_flip
    report = evaluate_default_flip(observations)
    print(report["decision"], report["evaluated_cells"])
    if report["decision"] == "rollback":
        print(report["rollback_triggers"])
    elif not report["ready"]:
        print(report["missing_cells"], report["input_errors"])
        print(report["failed_threshold_cells"], report["regressed_vs_baseline_cells"])

Cells use host_shape/workload/mode/thermal. Coverage counts each legal cell
with all required metric fields once. A bad value fails the observation even
when the fields are complete. Both modes require valid input. Only target_sm86
must pass the absolute performance and quality gates. Warm comparisons require
an unambiguous pair on the same host. The llama floor is 92% of the smaller
of the target's reported baseline and the measured legacy throughput.

Rollback triggers append the metric name to the cell path. A severe target
measurement takes precedence even if another field is malformed, a duplicate
exists or other cells are missing. All diagnostics are unique and sorted.
Any input error blocks a flip, even alongside 36 healthy observations.
The optional config dict is reserved and cannot override the fixed policy.

Comparisons use the exact decimal spelling of each finite float, with no
relative or absolute tolerance. TTFT includes the decimal limit of 1.15 times
the baseline. For float inputs it also accepts exact equality to Python's
1.15 * baseline_ttft_ms, which can round upward (e.g. 16.92 gives
19.458000000000002). The next float above both limits fails.

Run the focused CPU tests from the repository root with
    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_three_host_cc_flip_gate.py" -v
"""

import math
from fractions import Fraction
from itertools import product


HOST_SHAPES = ("original_exe", "renamed_exe", "python_host")
WORKLOADS = ("cycles", "llama", "ptx_ocloc_health")

_DIMENSIONS = {
    "host_shape": HOST_SHAPES,
    "workload": WORKLOADS,
    "mode": ("legacy_auto", "target_sm86"),
    "thermal": ("cold", "warm"),
}
_EXPECTED = frozenset(product(*_DIMENSIONS.values()))
_FIELDS = {
    "cycles": (
        "rendered_count", "required_count", "mae_255", "max_mae_255", "psnr_db",
    ),
    "llama": (
        "gpu_offload_layers", "perplexity", "baseline_perplexity", "ttft_ms",
        "baseline_ttft_ms", "tok_per_s", "baseline_tok_per_s",
    ),
    "ptx_ocloc_health": (
        "compiled_count", "attempted_count", "max_compile_wall_s",
        "hang_timeout_s", "cache_error_count",
    ),
}
_COUNTS = {
    "rendered_count", "required_count", "gpu_offload_layers",
    "compiled_count", "attempted_count", "cache_error_count",
}
_FIXED = {"required_count": 9, "max_mae_255": Fraction("0.002"), "hang_timeout_s": 120}


def _is_number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _read_metrics(workload, raw):
    """Keep independently usable measurements for the rollback checks."""
    values = {}
    errors = []
    if not isinstance(raw, dict):
        return values, ["metrics must be a dict"]

    fields = _FIELDS[workload]
    for name in fields:
        value = raw.get(name)
        if not _is_number(value) or (name in _COUNTS and type(value) is not int):
            errors.append(f"invalid metrics.{name}")
            continue
        # Decimal input boundaries such as 100 * 1.15 must include exactly 115.
        number = Fraction(str(value)) if type(value) is float else value
        if name in _FIXED and number != _FIXED[name]:
            errors.append(f"invalid metrics.{name}")
            continue
        values[name] = number
    if any(not _is_number(v) for k, v in raw.items() if k not in fields):
        errors.append("invalid extra metric")
    return values, errors


def _ttft_within_limit(elapsed, baseline):
    if elapsed <= baseline * Fraction("1.15"):
        return True
    # Only float inputs were converted to Fractions. Recover those original
    # floats to recognize the caller's product without rounding integer data.
    return (
        isinstance(elapsed, Fraction)
        and isinstance(baseline, Fraction)
        and float(elapsed) == 1.15 * float(baseline)
    )


def _passes_thresholds(workload, m):
    if workload == "cycles":
        return (
            m["rendered_count"] == m["required_count"]
            and m["mae_255"] <= m["max_mae_255"]
            and m["psnr_db"] >= 50
        )
    if workload == "llama":
        baseline = m["baseline_perplexity"]
        return (
            m["gpu_offload_layers"] > 0
            and baseline > 0
            and abs(m["perplexity"] - baseline) <= baseline * Fraction("0.01")
            and _ttft_within_limit(m["ttft_ms"], m["baseline_ttft_ms"])
            and m["baseline_tok_per_s"] > 0
            and m["tok_per_s"] >= m["baseline_tok_per_s"] * Fraction("0.90")
        )
    return (
        m["compiled_count"] == m["attempted_count"]
        and m["attempted_count"] > 0
        and m["max_compile_wall_s"] < m["hang_timeout_s"]
        and m["cache_error_count"] == 0
    )


def _rollback_metrics(workload, m):
    if workload == "cycles":
        if "mae_255" in m and m["mae_255"] > Fraction("0.05"):
            yield "mae_255"
        if "psnr_db" in m and m["psnr_db"] < 35:
            yield "psnr_db"
    elif workload == "llama":
        if "tok_per_s" in m and "baseline_tok_per_s" in m:
            if m["tok_per_s"] < m["baseline_tok_per_s"] * Fraction("0.75"):
                yield "tok_per_s"
    elif "max_compile_wall_s" in m and m["max_compile_wall_s"] >= _FIXED["hang_timeout_s"]:
        yield "max_compile_wall_s"


def _regressed(workload, target, legacy):
    if workload == "cycles":
        return target["mae_255"] > legacy["mae_255"] + Fraction("0.001")
    if workload == "llama":
        baseline = min(target["baseline_tok_per_s"], legacy["tok_per_s"])
        return target["tok_per_s"] < baseline * Fraction("0.92")
    baseline = legacy["max_compile_wall_s"]
    if baseline == 0:
        return target["max_compile_wall_s"] != 0
    return target["max_compile_wall_s"] > baseline * Fraction("1.25")


def evaluate_default_flip(observations: list[dict], *, config: dict | None = None) -> dict:
    """Return flip, hold or rollback and the evidence for the decision."""
    if config is not None and not isinstance(config, dict):
        raise TypeError("config must be a dict or None")

    errors = set()
    seen = set()
    covered = set()
    failed = set()
    triggers = set()
    warm = {}
    if not isinstance(observations, list):
        errors.add("observations must be a list")
        observations = []

    for row in observations:
        if not isinstance(row, dict):
            errors.add("observation must be a dict")
            continue
        key = tuple(row.get(name) for name in _DIMENSIONS)
        invalid = [
            name for name, value in zip(_DIMENSIONS, key)
            if type(value) is not str or value not in _DIMENSIONS[name]
        ]
        if invalid:
            errors.update(f"invalid {name}" for name in invalid)
            continue

        host, workload, mode, thermal = key
        cell = "/".join(key)
        duplicate = key in seen
        if duplicate:
            errors.add(f"{cell}: duplicate observation")
        seen.add(key)

        raw = row.get("metrics")
        if isinstance(raw, dict) and all(name in raw for name in _FIELDS[workload]):
            covered.add(key)
        metrics, problems = _read_metrics(workload, raw)
        if problems:
            errors.update(f"{cell}: {problem}" for problem in problems)
            failed.add(cell)
        if mode == "target_sm86":
            triggers.update(f"{cell}/{name}" for name in _rollback_metrics(workload, metrics))
            if not problems and not _passes_thresholds(workload, metrics):
                failed.add(cell)
        if thermal == "warm":
            # Discard both sides of a duplicate instead of choosing by arrival order.
            warm[host, workload, mode] = None if duplicate or problems else metrics

    regressed = []
    for host, workload in product(HOST_SHAPES, WORKLOADS):
        target = warm.get((host, workload, "target_sm86"))
        legacy = warm.get((host, workload, "legacy_auto"))
        if target and legacy and _regressed(workload, target, legacy):
            regressed.append(f"{host}/{workload}/target_sm86/warm")

    missing = sorted("/".join(key) for key in _EXPECTED - covered)
    ready = not (missing or failed or regressed or triggers or errors)
    return {
        "decision": "rollback" if triggers else "flip" if ready else "hold",
        "ready": ready,
        "missing_cells": missing,
        "failed_threshold_cells": sorted(failed),
        "regressed_vs_baseline_cells": sorted(regressed),
        "rollback_triggers": sorted(triggers),
        "input_errors": sorted(errors),
        "evaluated_cells": len(covered),
    }
