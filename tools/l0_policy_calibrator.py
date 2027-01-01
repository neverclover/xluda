"""Refit Level Zero host costs from CPU-side timing samples in microseconds.

Use calibrate_cost_model(samples) for a frozen l0_graph_policy.CostModel or
build_calibration_report(samples) for JSON-compatible data. For example,
calibrate_cost_model([{"kind": "direct", "num_nodes": 4, "host_us_total": 100.0}])
updates the direct launch cost. Each missing kind retains measured_cost_model's
values, so an empty mixed data set returns the measured baseline. No policy
source or calibration data is written.

For a standalone replay fit, omit kind and pass the known recording setup
cost explicitly. For example, calibrate_replay_params(rows,
fixed_cl_create_overhead_us=base.cl_create_overhead_us, base_model=base,
is_immediate_stream=False) fits queue measurements. In a mixed fit, select
the baseline with is_immediate_stream, api ("ex2" or "launch") and
rebind_mode ("reset" or "fresh"). The report includes per-kind sample
counts and validation_errors. Check these before adopting its model.

In l0_graph_policy._choices and _Cost.score, n = num_nodes, R is
replays_per_recording (1 for dynamic shapes), F = prod_flush_us and Q is
zero on immediate streams or non_imm_queue_extra_us on queues. The host
estimates returned by choose_dispatch are per node:

    direct_l0 = direct_launch_host_us + wrapper_overhead_us + F/n
    command_list_replay = (cl_replay_host_us + F + Q)/n
                          + (cl_create_overhead_us + n*rerecord_per_node_us)/(n*R)

Samples measure one whole batch, i.e. n times the corresponding estimate.
For kind="direct", the sample's optional wrapper_overhead_us is the TOTAL
known offset (default 0), so supply n*model.wrapper_overhead_us + F when
both are included. Fit host_us_total - offset against n through the origin.
For kind="replay", supply num_nodes, replays_per_recording and host_us_total.
Fit host_us_total - F - Q - cl_create_overhead_us/R against [1, n/R].
Optional flush_us and queue_extra_us override the effective batch costs.
Use the effective R in samples. The policy computes the amortized recording
cost at dispatch time, so only the two replay coefficients need replacing.

The measured baseline selects immediate or queue points. Its direct cost
is the nonnegative ex2 batch slope or single_launch_host_us for launch.
Replay submit is the mean replay_run_host_us. Fixed creation and per-node
recording costs are the nonnegative intercept and slope of warm reset or
fresh recording times. Measured submit costs already include flush and queue
work, so both extra terms and the default Python wrapper are zero.

Direct fitting scales both vectors before taking dot products. Replay
fitting translates and scales the two axes before forming the unregularized
normal equations, then converts the coefficients back to microseconds.
For each observation with offsets, allow one floating-point step of its
original total on either side of the adjusted target. If all intervals
overlap, fit a constant within their intersection. Without offsets, only
identical targets qualify. Identical n/R ratios always fail the rank check.

Run the CPU-only suite from the worktree root with
    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_l0_policy_calibrator.py" -v
Append -k CalibrationBoundaryTests to run only the boundary and stress tests.
"""

import importlib.util
import math
import sys
from dataclasses import fields, replace
from functools import cache
from pathlib import Path


@cache
def _load_policy():
    """Reuse the sibling's registered module so CostModel keeps its identity."""
    path = Path(__file__).resolve().parent / "l0_graph_policy.py"
    name = "tools.l0_graph_policy"
    for alias in (name, "l0_graph_policy"):
        existing = sys.modules.get(alias)
        source = getattr(existing, "__file__", None)
        if source and Path(source).resolve() == path:
            return existing
    if name in sys.modules:
        name = __name__ + "._policy"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load sibling l0_graph_policy")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def _number(value, name: str) -> float:
    if type(value) in (int, float):
        try:
            result = float(value)
        except OverflowError:
            pass
        else:
            if math.isfinite(result):
                return result
    raise ValueError(f"{name} must be a finite number")


def _nonnegative(value, name: str) -> float:
    result = _number(value, name)
    if result < 0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def _dot(a, b) -> float:
    try:
        return _number(math.fsum(x * y for x, y in zip(a, b)), "dot product")
    except OverflowError:
        raise ValueError("dot product exceeds the finite range") from None


def _system(matrix, rhs):
    """Validate dimensions and copy both arrays before elimination."""
    if not isinstance(matrix, list) or not matrix or not isinstance(matrix[0], list):
        raise ValueError("expected a nonempty matrix")
    width = len(matrix[0])
    if not width or any(not isinstance(row, list) or len(row) != width for row in matrix):
        raise ValueError("expected nonempty rows of equal length")
    if not isinstance(rhs, list) or len(rhs) != len(matrix):
        raise ValueError("one target is required per row")
    return (
        [[_number(x, "matrix entry") for x in row] for row in matrix],
        [_number(y, "target") for y in rhs],
    )


def solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve a nonempty square system by Gaussian elimination with partial pivoting."""
    a, b = _system(matrix, rhs)
    n = len(a)
    if len(a[0]) != n:
        raise ValueError("matrix must be square")
    for col in range(n):
        pivot = max(range(col, n), key=lambda i: abs(a[i][col]))
        if abs(a[pivot][col]) < 1e-15:
            raise ValueError("singular matrix")
        a[col], a[pivot] = a[pivot], a[col]
        b[col], b[pivot] = b[pivot], b[col]
        for i in range(col + 1, n):
            factor = a[i][col] / a[col][col]
            for j in range(col + 1, n):
                a[i][j] = _number(a[i][j] - factor * a[col][j], "elimination result")
            b[i] = _number(b[i] - factor * b[col], "elimination result")

    solution = [0.0] * n
    for i in reversed(range(n)):
        remaining = b[i] - _dot(a[i][i + 1:], solution[i + 1:])
        solution[i] = _number(remaining / a[i][i], "solution")
    return solution


def least_squares(
    design: list[list[float]], targets: list[float], *, ridge: float = 1e-9
) -> dict:
    """Solve (X^T X + ridge I) beta = X^T y for m >= k >= 1.

    The residual norm is sqrt(SSE). R squared is 1 - SSE/SST for SST > 0.
    When SST is zero it is 1.0 if SSE < 1e-12 and 0.0 otherwise.
    """
    ridge = _nonnegative(ridge, "ridge")
    x, y = _system(design, targets)
    m, k = len(x), len(x[0])
    if m < k:
        raise ValueError("too few samples for the number of features")
    # Identical ratios can leave a nonzero pivot from rounding in X^T X.
    if ridge == 0 and k > 1 and all(row == x[0] for row in x):
        raise ValueError("singular design matrix")
    columns = list(zip(*x))
    gram = [[_dot(a, b) for b in columns] for a in columns]
    for j in range(k):
        gram[j][j] += ridge
    coef = solve_linear_system(gram, [_dot(col, y) for col in columns])
    errors = [target - _dot(row, coef) for row, target in zip(x, y)]
    sse = _dot(errors, errors)
    mean = y[0] if min(y) == max(y) else math.fsum(value / m for value in y)
    deviations = [value - mean for value in y]
    sst = _dot(deviations, deviations)
    r_squared = 1.0 - sse / sst if sst > 0 else float(sse < 1e-12)
    return {
        "coef": coef,
        "residual_norm": math.sqrt(sse),
        "r_squared": _number(r_squared, "r_squared"),
        "n_samples": m,
        "n_features": k,
    }


def _check_samples(samples):
    if not isinstance(samples, list) or any(not isinstance(s, dict) for s in samples):
        raise ValueError("samples must be a list of dictionaries")


def _positive_count(value, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    _number(value, name)
    return value


def _measurement(sample: dict) -> tuple[int, float]:
    n = _positive_count(sample.get("num_nodes"), "num_nodes")
    total = _number(sample.get("host_us_total"), "host_us_total")
    if total <= 0:
        raise ValueError("host_us_total must be positive")
    return n, total


def calibrate_direct_launch_us(samples: list[dict]) -> float:
    """Fit per-node direct launch time after subtracting each batch offset."""
    _check_samples(samples)
    if not samples:
        raise ValueError("direct calibration requires at least one sample")
    nodes, targets = [], []
    for sample in samples:
        n, total = _measurement(sample)
        offset = _nonnegative(sample.get("wrapper_overhead_us", 0.0), "wrapper_overhead_us")
        nodes.append(float(n))
        targets.append(total - offset)
    # Keep products bounded even if n*n or n*total would overflow. Since
    # every n is positive, the largest normalized count is exactly one.
    node_scale = max(nodes)
    time_scale = max(map(abs, targets)) or 1.0
    x = [n / node_scale for n in nodes]
    y = [t / time_scale for t in targets]
    slope = (_dot(x, y) / _dot(x, x)) * (time_scale / node_scale)
    return _nonnegative(slope, "direct_launch_host_us")


def _stream_check(is_immediate_stream):
    if type(is_immediate_stream) is not bool:
        raise ValueError("is_immediate_stream must be a boolean")


def _sample_value(sample, names, default):
    present = [key for key in names if key in sample]
    if len(present) > 1:
        raise ValueError(f"multiple values for {names[0]}")
    return sample[present[0]] if present else default


def _fit_replay_line(ratios, targets):
    """Fit t = submit + record * ratio in coordinates spanning the data."""
    x0, y0 = min(ratios), min(targets)
    # Equal ratios still yield an all-zero feature and fail the rank check.
    dx = max(ratios) - x0 or 1.0
    dy = max(targets) - y0 or 1.0
    design = [[1.0, (x - x0) / dx] for x in ratios]
    adjusted = [(y - y0) / dy for y in targets]
    intercept, slope = least_squares(design, adjusted, ridge=0.0)["coef"]
    record = slope * dy / dx
    submit = y0 + intercept * dy - record * x0
    return submit, record


def calibrate_replay_params(
    samples: list[dict],
    *,
    fixed_cl_create_overhead_us: float = 0.0,
    is_immediate_stream: bool = True,
    base_model=None,
) -> dict:
    """Fit replay submission and recording slope with a fixed creation cost.

    At least two distinct n/R ratios are needed. The key "R" is an alias
    for replays_per_recording. Flush accepts prod_flush_us or flush as aliases for flush_us.
    queue_extra is an alias for queue_extra_us. A non_imm_queue_extra_us
    model override applies only on non-immediate streams.
    """
    _check_samples(samples)
    _stream_check(is_immediate_stream)
    fixed = _nonnegative(fixed_cl_create_overhead_us, "fixed_cl_create_overhead_us")
    if len(samples) < 2:
        raise ValueError("replay calibration requires at least two samples")
    if base_model is None:
        base_model = _load_policy().measured_cost_model(is_immediate_stream=is_immediate_stream)
    default_flush = getattr(base_model, "prod_flush_us", None)
    default_queue = getattr(base_model, "non_imm_queue_extra_us", None)
    ratios, targets = [], []
    lower, upper = -math.inf, math.inf
    for sample in samples:
        n, total = _measurement(sample)
        count = _sample_value(sample, ("replays_per_recording", "R"), None)
        r = _positive_count(count, "replays_per_recording")
        flush = _sample_value(sample, ("flush_us", "prod_flush_us", "flush"), default_flush)
        queue_cost = _nonnegative(
            sample.get("non_imm_queue_extra_us", default_queue), "non_imm_queue_extra_us"
        )
        queue = _sample_value(
            sample, ("queue_extra_us", "queue_extra"), 0.0 if is_immediate_stream else queue_cost
        )
        offset = _nonnegative(flush, "flush_us") + _nonnegative(queue, "queue_extra_us")
        target = _number(total - offset - fixed / r, "adjusted host time")
        ratios.append(n / r)
        targets.append(target)
        # Subtracting a large creation cost from rounded batch times can
        # make a constant submit cost appear to vary with the reuse count.
        uncertainty = math.ulp(total) if offset or fixed else 0.0
        lower = max(lower, target - uncertainty)
        upper = min(upper, target + uncertainty)
    if lower <= upper:
        origin = min(targets)
        mean = origin + math.fsum(t - origin for t in targets) / len(targets)
        # Keep the least-squares constant within even the narrowest interval.
        common = min(upper, max(lower, mean))
        targets = [common] * len(targets)
    submit, record = _fit_replay_line(ratios, targets)
    return {
        "cl_replay_host_us": _nonnegative(submit, "cl_replay_host_us"),
        "rerecord_per_node_us": _nonnegative(record, "rerecord_per_node_us"),
    }


def calibrate_cost_model(
    samples: list[dict],
    *,
    is_immediate_stream: bool = True,
    api: str = "ex2",
    rebind_mode: str = "reset",
) -> object:
    """Replace only costs with supplied direct or replay samples."""
    _check_samples(samples)
    _stream_check(is_immediate_stream)
    if api not in ("ex2", "launch"):
        raise ValueError("unsupported api")
    if rebind_mode not in ("reset", "fresh"):
        raise ValueError("unsupported rebind_mode")
    direct, replay = [], []
    for sample in samples:
        kind = sample.get("kind")
        if kind == "direct":
            direct.append(sample)
        elif kind == "replay":
            replay.append(sample)
        else:
            raise ValueError("sample kind must be direct or replay")
    base = _load_policy().measured_cost_model(
        is_immediate_stream=is_immediate_stream, api=api, rebind_mode=rebind_mode
    )
    changes = {}
    if direct:
        changes["direct_launch_host_us"] = calibrate_direct_launch_us(direct)
    if replay:
        replay_params = calibrate_replay_params(
            replay,
            fixed_cl_create_overhead_us=base.cl_create_overhead_us,
            is_immediate_stream=is_immediate_stream,
            base_model=base,
        )
        changes.update(replay_params)
    return replace(base, **changes)


def validate_calibrated_model_dict(d: dict) -> list[str]:
    """Check model timings without raising or including input values in errors."""
    if not isinstance(d, dict):
        return ["model must be a dictionary"]
    errors = []
    for field in fields(_load_policy().CostModel):
        name = field.name
        positive = name in ("direct_launch_host_us", "cl_replay_host_us")
        if not positive and name not in d:
            continue
        try:
            value = _nonnegative(d.get(name), name)
        except ValueError as error:
            errors.append(str(error))
        else:
            if positive and value == 0:
                errors.append(f"{name} must be positive")
    return errors


def build_calibration_report(
    samples: list[dict],
    *,
    is_immediate_stream: bool = True,
    api: str = "ex2",
    rebind_mode: str = "reset",
) -> dict:
    """Return calibrated costs, validation findings and counts by sample kind."""
    model = calibrate_cost_model(
        samples, is_immediate_stream=is_immediate_stream, api=api, rebind_mode=rebind_mode
    ).to_dict()
    direct_count = sum(sample["kind"] == "direct" for sample in samples)
    return {
        "is_immediate_stream": is_immediate_stream,
        "api": api,
        "rebind_mode": rebind_mode,
        "model": model,
        "validation_errors": validate_calibrated_model_dict(model),
        "sample_counts": {"direct": direct_count, "replay": len(samples) - direct_count},
    }
