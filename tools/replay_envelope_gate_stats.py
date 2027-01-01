"""CPU-only statistics for the L0 command-list replay whitelist gate.

Use summarize_box(box) for timing checks alone. For promotion, supply the
measured canonical FA latency alongside the matrix and check "approved".

    from tools.replay_envelope_gate_stats import evaluate_envelope
    report = evaluate_envelope(boxes, canonical_fa_decode_ms=measured_ms)
    if not report["approved"]:
        print(report["missing_box_keys"], report["duplicate_box_keys"])
        print(report["failed_box_ids"], report["input_errors"])
        print(report["fa_guard_checked"], report["fa_guard_passed"])

Run the CPU tests for this module from the repository root with Python 3.13.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_replay_envelope_gate_stats.py" -v

Each box has a string box_id, queue_kind,
out_pointer_mode, stream_mode, pairs_us (positive [direct, replay] times
in microseconds), and replay_mean_alloc_count_per_iter.

For sorted x of length n and 0 <= q <= 1, let pos = (n - 1) * q,
i = floor(pos), j = ceil(pos). P(q) = x[i] + (pos - i) * (x[j] - x[i]).
For [1, 2, 3, 4, 10], P10 has pos = 0.4 and equals 1 + 0.4 * (2 - 1)
= 1.4. The median is P(0.5) = 3. A singleton gives its sole value.
For [10, 20], P10 = 10 + 0.1 * (20 - 10) = 11.

Preserve pairing to form r_i = direct_us_i / replay_us_i (above 1 is
faster). By default median(r) >= 1.02, P10(r) >= 1.0, and independently
P10(direct_us) / P10(replay_us) >= 1.0 must all hold. The win fraction
is count(r_i >= 1.0) / n, including ties, and must be >= 0.5.

The default matrix is immediate/regular x fixed/rotated x same_stream/
cross_stream. Supply required_boxes as a list of dicts with those three
dimensions to replace the coverage requirement. All supplied boxes must
pass, including extra boxes. max_replay_alloc_ratio is the inclusive cap
on mean extra heap allocations per iteration (default 1.0). Compare the
raw finite, nonnegative count directly. Promotion also requires a measured
finite canonical FA decode time in (0, max_canonical_fa_decode_ms] (0.312 ms
by default).

Coverage counts valid dimension triples even if their timings are bad.
Missing and repeated triples are reported once each in sorted order.
Failed IDs are sorted lexicographically with one entry per failed box.
The boxes list and evaluated_box_count include successful timing summaries
in input order, including those that fail a gate. Malformed boxes are
reported in input_errors and failed_box_ids (using the input index when
the ID is unavailable). Promotion requires at least one summary.
"""

from itertools import product
import math


_QUEUES = ("immediate", "regular")
_POINTERS = ("fixed", "rotated")
_STREAMS = ("same_stream", "cross_stream")


def _finite(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        # An integer outside the floating-point range cannot be timed here.
        return False


def _percentile_sorted(values: list[float], q: float) -> float:
    pos = (len(values) - 1) * q
    i = math.floor(pos)
    j = math.ceil(pos)
    left, right = values[i], values[j]
    fraction = pos - i
    if left < 0 < right:
        # Avoid overflowing the difference of opposite-sign finite values.
        return (1 - fraction) * left + fraction * right
    return left + fraction * (right - left)


def linear_percentile(values: list[float], q: float) -> float:
    """Return the inclusive linear percentile without changing the input."""
    if not _finite(q) or not 0 <= q <= 1:
        raise ValueError("q must be a finite number in [0, 1]")
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError("values must be a nonempty sequence")
    if not all(_finite(value) for value in values):
        raise ValueError("values must contain only finite numbers")
    return _percentile_sorted(sorted(values), q)


def summarize_box(
    box: dict, *, min_median_ratio: float = 1.02, min_p10_ratio: float = 1.0
) -> dict:
    """Summarize paired timings. Raise ValueError for malformed samples."""
    if not isinstance(box, dict) or not isinstance(box.get("box_id"), str):
        raise ValueError("box_id must be a string")
    pairs = box.get("pairs_us")
    if not isinstance(pairs, (list, tuple)) or not pairs:
        raise ValueError("pairs_us must be a nonempty sequence")

    direct, replay, ratios = [], [], []
    for index, pair in enumerate(pairs):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"pairs_us[{index}] must contain two durations")
        d, r = pair
        if not (_finite(d) and d > 0 and _finite(r) and r > 0):
            raise ValueError(f"pairs_us[{index}] durations must be finite and positive")
        ratio = d / r
        if not math.isfinite(ratio) or ratio <= 0:
            raise ValueError(f"pairs_us[{index}] ratio outside floating-point range")
        direct.append(d)
        replay.append(r)
        ratios.append(ratio)

    # Sort only after pairing. Reuse each ordering for both P10 and median.
    ratios.sort()
    direct.sort()
    replay.sort()
    median_ratio = _percentile_sorted(ratios, 0.5)
    p10_ratio = _percentile_sorted(ratios, 0.10)
    duration_ratio = _percentile_sorted(direct, 0.10) / _percentile_sorted(replay, 0.10)
    win_fraction = sum(ratio >= 1.0 for ratio in ratios) / len(ratios)
    passed_median = median_ratio >= min_median_ratio
    passed_p10 = p10_ratio >= min_p10_ratio and duration_ratio >= min_p10_ratio
    passed_wins = win_fraction >= 0.5
    return {
        "box_id": box["box_id"],
        "n_pairs": len(ratios),
        "median_ratio": median_ratio,
        "p10_ratio_of_ratios": p10_ratio,
        "ratio_of_p10_durations": duration_ratio,
        "min_ratio": ratios[0],
        "win_fraction": win_fraction,
        "direct_median_us": _percentile_sorted(direct, 0.5),
        "replay_median_us": _percentile_sorted(replay, 0.5),
        "passed_median": passed_median,
        "passed_p10_strict": passed_p10,
        "passed_win_fraction": passed_wins,
        "passed_all": passed_median and passed_p10 and passed_wins,
    }


def _box_key(box: dict) -> tuple[str, str, str]:
    if not isinstance(box, dict):
        raise ValueError("expected a box dict")
    queue = box.get("queue_kind")
    pointer = box.get("out_pointer_mode")
    stream = box.get("stream_mode")
    if queue not in _QUEUES:
        raise ValueError("missing or invalid queue_kind")
    if pointer not in _POINTERS:
        raise ValueError("missing or invalid out_pointer_mode")
    if stream not in _STREAMS:
        raise ValueError("missing or invalid stream_mode")
    return queue, pointer, stream


def evaluate_envelope(
    matrix_boxes: list[dict],
    *,
    required_boxes: list[dict] | None = None,
    min_median_ratio: float = 1.02,
    min_p10_ratio: float = 1.0,
    canonical_fa_decode_ms: float | None = None,
    max_canonical_fa_decode_ms: float = 0.312,
    max_replay_alloc_ratio: float = 1.0,
) -> dict:
    """Evaluate coverage, paired timings, per-box allocations and the FA guard."""
    errors = []
    if required_boxes is None:
        required = set(product(_QUEUES, _POINTERS, _STREAMS))
    else:
        required = set()
        for index, spec in enumerate(required_boxes):
            try:
                required.add(_box_key(spec))
            except ValueError as exc:
                errors.append(f"required_boxes[{index}]: {exc}")

    seen, duplicates = set(), set()
    summaries, failed = [], []
    for index, box in enumerate(matrix_boxes):
        box_id = box.get("box_id") if isinstance(box, dict) else None
        if not isinstance(box_id, str):
            box_id = f"matrix_boxes[{index}]"
        try:
            key = _box_key(box)
            if key in seen:
                duplicates.add(key)
            seen.add(key)
            summary = summarize_box(
                box, min_median_ratio=min_median_ratio, min_p10_ratio=min_p10_ratio
            )
            summaries.append(summary)
            alloc = box.get("replay_mean_alloc_count_per_iter")
            if not _finite(alloc) or alloc < 0:
                raise ValueError("replay_mean_alloc_count_per_iter must be finite and nonnegative")
        except ValueError as exc:
            errors.append(f"{box_id}: {exc}")
            failed.append(box_id)
            continue
        if not summary["passed_all"] or not alloc <= max_replay_alloc_ratio:
            failed.append(box_id)

    missing = required - seen
    fa_checked = canonical_fa_decode_ms is not None
    fa_passed = (
        fa_checked
        and _finite(canonical_fa_decode_ms)
        and 0 < canonical_fa_decode_ms <= max_canonical_fa_decode_ms
    )
    return {
        "approved": bool(summaries) and not (missing or duplicates or errors or failed) and fa_passed,
        "boxes": summaries,
        "missing_box_keys": sorted(missing),
        "duplicate_box_keys": sorted(duplicates),
        "failed_box_ids": sorted(failed),
        "fa_guard_checked": fa_checked,
        "fa_guard_passed": fa_passed,
        "evaluated_box_count": len(summaries),
        "input_errors": errors,
    }
