"""Roll up CPU-side measurements for ROADMAP.md Principle 3 (observability
and Never-Silent-Wrong). All durations are in milliseconds. Schema version 1
uses None for unavailable metrics so JSON consumers can distinguish them from
measured zeros.

Public API
    validate_samples_ms(samples) -> list[float]
        Copy finite, nonnegative int or float samples, preserving order.
    percentile_nearest_rank(samples, q) -> float | None
        Select one-based rank ceil(q / 100 * n), with q=0 selecting the minimum.
    percentile_linear(samples, q) -> float | None
        Interpolate at zero-based position (q / 100) * (n - 1). The result
        stays between the two bracketing samples even after float rounding.
    latency_summary(samples) -> dict
        Report count, extrema, arithmetic mean, nearest-rank p50/p95/p99 and
        a separately labeled linear p95. Empty input has count 0 and all
        latency statistics (including both percentile functions) return None.
    speedup_ratio(baseline_ms, candidate_ms) -> dict
        Divide baseline by candidate. Missing times and a zero baseline yield
        None with a reason. A zero candidate may reflect timer resolution and
        is a suspicious measurement, never an infinite speedup.
    routing_share(counter_deltas) -> dict
        Report fractions of total launches by backend. With no launches all
        shares are None. An absent ESIMD counter also has an unknown share.
    build_metrics_snapshot(samples_ms, *, baseline_ms=None, candidate_ms=None,
                           backend_counts=None, extra_meta=None) -> dict
        Combine latency, optional speedup and routing, and a shallow metadata
        copy. Omitted sections are None. The complete snapshot is checked
        for strict JSON serialization before it is returned.

Samples are consumed once without mutating caller lists. Wrong sample or
counter types (including bool) raise TypeError. Negative or nonfinite times,
negative counts, float overflow, and JSON serialization failures
raise ValueError. Percentiles require a finite q in [0, 100] even on empty
input. Boolean and out-of-range q values raise ValueError.

Example with this module loaded as metrics
    snapshot = metrics.build_metrics_snapshot(
        [1.0, 2.0, 3.0], baseline_ms=6.0, candidate_ms=2.0,
        backend_counts={"esimd": 0, "onednn": 7},
    )
    # p50 is 2.0 ms, speedup is 3.0, and the measured ESIMD share is 0.0.
    # With no launches, the ESIMD share would be None.

Run the full offline CPU suite from the repository root with
    python -B -m unittest discover -s tests/runtime_reliability -p "test_metrics_rollup.py" -v
Append -k TestRollupBoundaries to run only the boundary and stress tests.
They use fixed random seeds and an independent rational interpolation check.
"""

import json
import math
from collections.abc import Iterable, Mapping
from statistics import mean


METRICS_SCHEMA_VERSION = 1


def _duration_ms(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float, excluding bool")
    try:
        duration = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds the finite float range") from exc
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return duration


def validate_samples_ms(samples: Iterable[float]) -> list[float]:
    """Return a validated float copy, including an empty list for no samples."""
    return [_duration_ms(value, f"samples[{i}]") for i, value in enumerate(samples)]


def _validate_q(q: float) -> float:
    if not isinstance(q, (int, float)):
        raise TypeError("q must be an int or float")
    if isinstance(q, bool) or not 0.0 <= q <= 100.0:
        raise ValueError("q must be a finite percentage in [0, 100], excluding bool")
    return float(q)


def _nearest_rank_sorted(s: list[float], q: float) -> float | None:
    n = len(s)
    if not n:
        return None
    if q == 0:
        return s[0]
    rank = max(1, math.ceil(q / 100.0 * n))
    return s[min(n - 1, max(0, rank - 1))]


def percentile_nearest_rank(samples: Iterable[float], q: float) -> float | None:
    """Return the nearest-rank percentile, always an observed value if present."""
    q = _validate_q(q)
    return _nearest_rank_sorted(sorted(validate_samples_ms(samples)), q)


def _linear_sorted(s: list[float], q: float) -> float | None:
    n = len(s)
    if not n:
        return None
    if n == 1:
        return s[0]
    pos = (q / 100.0) * (n - 1)
    lo = math.floor(pos)
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    value = s[lo] * (1.0 - frac) + s[hi] * frac
    # Separately rounded products can overshoot even for identical samples.
    return min(s[hi], max(s[lo], value))


def percentile_linear(samples: Iterable[float], q: float) -> float | None:
    """Return the percentile interpolated between adjacent sorted samples."""
    q = _validate_q(q)
    return _linear_sorted(sorted(validate_samples_ms(samples)), q)


def latency_summary(samples: Iterable[float]) -> dict:
    """Validate and sort once for all latency statistics."""
    s = sorted(validate_samples_ms(samples))
    return {
        "count": len(s),
        "min_ms": s[0] if s else None,
        "max_ms": s[-1] if s else None,
        "mean_ms": mean(s) if s else None,
        "p50_ms": _nearest_rank_sorted(s, 50),
        "p95_ms": _nearest_rank_sorted(s, 95),
        "p99_ms": _nearest_rank_sorted(s, 99),
        "p95_linear_ms": _linear_sorted(s, 95),
    }


def speedup_ratio(baseline_ms: float | None, candidate_ms: float | None) -> dict:
    """Report baseline / candidate with the input times and a reason code."""
    if baseline_ms is not None:
        baseline_ms = _duration_ms(baseline_ms, "baseline_ms")
    if candidate_ms is not None:
        candidate_ms = _duration_ms(candidate_ms, "candidate_ms")

    speedup = None
    if baseline_ms is None or candidate_ms is None:
        reason = "missing_measurement"
    elif baseline_ms <= 0:
        reason = "zero_or_nonpositive_baseline"
    elif candidate_ms == 0:
        reason = "zero_candidate_time_suspicious_measurement"
    else:
        speedup = baseline_ms / candidate_ms
        if not math.isfinite(speedup):
            raise ValueError("speedup exceeds the finite float range")
        reason = "ok"
    return {
        "speedup": speedup,
        "baseline_ms": baseline_ms,
        "candidate_ms": candidate_ms,
        "reason": reason,
    }


def routing_share(counter_deltas: Mapping[str, int]) -> dict:
    """Compute per-backend launch fractions, preserving unknown shares as None."""
    if not isinstance(counter_deltas, Mapping):
        raise TypeError("counter_deltas must be a mapping of backend names to counts")
    counts = dict(counter_deltas)
    for backend, count in counts.items():
        if not isinstance(backend, str):
            raise TypeError("backend names must be strings")
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError(f"count for {backend!r} must be an int, excluding bool")
        if count < 0:
            raise ValueError(f"count for {backend!r} must be nonnegative")

    total = sum(counts.values())
    shares = {
        key: counts[key] / total if total else None for key in sorted(counts)
    }
    if total == 0:
        note = "no_launches_recorded"
    elif "esimd" not in shares:
        note = "esimd_key_absent"
    else:
        note = "ok"
    return {
        "total": total,
        "shares": shares,
        "esimd_share": shares.get("esimd"),
        "note": note,
    }


def build_metrics_snapshot(
    samples_ms: Iterable[float],
    *,
    baseline_ms: float | None = None,
    candidate_ms: float | None = None,
    backend_counts: Mapping[str, int] | None = None,
    extra_meta: Mapping | None = None,
) -> dict:
    """Build a versioned snapshot, distinguishing omitted and empty sections."""
    if extra_meta is not None and not isinstance(extra_meta, Mapping):
        raise TypeError("extra_meta must be a mapping or None")
    snapshot = {
        "schema_version": METRICS_SCHEMA_VERSION,
        "latency": latency_summary(samples_ms),
        "speedup": (
            speedup_ratio(baseline_ms, candidate_ms)
            if baseline_ms is not None or candidate_ms is not None
            else None
        ),
        "routing": (
            routing_share(backend_counts) if backend_counts is not None else None
        ),
        "meta": dict(extra_meta) if extra_meta else {},
    }
    try:
        json.dumps(snapshot, allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(
            f"snapshot including extra_meta must be JSON serializable: {exc}"
        ) from exc
    return snapshot
