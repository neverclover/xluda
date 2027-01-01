"""Audit an ordered decode dispatch trace offline using only the standard library.

Run from the repository root with Python 3.13. Markdown is the default.

    python -B -X utf8 tools/decode_chain_trace_audit.py --input trace.jsonl
    python -B -X utf8 tools/decode_chain_trace_audit.py --input trace.json --warmup 0 --format json

Run the CPU-only suite from the same directory. Append -k AcceptanceTests
to select the boundary checks and the 1,000-event audit timing test. The
one-second limit covers audit_trace, including validation and both signature
analyses, with input construction and output rendering outside the timer.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_decode_chain_trace_audit.py" -v

Input is a UTF-8 JSON list of dicts, or one dict per nonblank JSONL line.
Each event describes one run, in time order. Required fields are

* gkey_id (opaque integer >= 0), qptr (integer > 0), live_graphs and
  scratch_cached (integers >= 0), rebound (bool) and host_us (time).
* mode_requested in {auto, replay, direct} and tier_executed in
  {command_list_replay, direct_l0, legacy_fallback}, both strings.
* sig_key, a nonempty list or tuple of integers, compared as a tuple.

Optional tier_host_us maps any subset of the three tiers to times. Optional
max_graphs is an integer >= 1 overriding --max-graphs-default (64) for one run.
Integers are exact Python ints. Times are nonnegative ints or floats finite
as floats, in microseconds. Booleans are excluded from all numeric fields.
The Python API accepts str subclasses such as StrEnum for mode, tier and
tier_host_us labels. Their underlying text must match a listed name exactly.
Extra event fields are ignored. Validation errors contain only positions,
schema field names and fixed reasons.

The first min(--warmup, N) events globally are warmup (default 20). Only
steady_state excludes them. Tier counts count executions. Rebind ratios use
rebound=true over the respective population (N or remaining runs), and replay
share uses replay executions over remaining runs. Host means use host_us over
all N or over all executions of each tier. Every empty denominator gives None.
Across all runs, non-direct fallback divides direct or legacy executions on
auto/replay requests by all auto/replay requests. Direct fallback divides
legacy executions on direct requests by all direct requests. Mean regret
averages max(0, executed estimate - cheapest listed estimate) over events
listing the executed tier in tier_host_us, including single-tier samples.
Graph and scratch maxima default to zero. Violations count events strictly
above the applicable graph limit and twice that limit, respectively.

Both signature analyses use all events, grouped solely by gkey_id in input
order. Each maximal constant run contributes one length, a proxy for
replays_per_recording. The median weights segments equally, taking the middle
length or averaging the middle pair (empty gives None and a maximum of zero).
Exact ping-pong detection takes the longest complete nonconstant repetition
at the earliest eligible start, breaking ties by smaller period. It resumes
at the first unused signature, so a partial final cycle remains eligible.
For example, eight AB pairs match periods 2 and 4 over the same 16 events
and yield one period-2 finding. Nine pairs extend only period 2 to 18 events.
Defaults are periods 2 through 4 and at least 4 full cycles. Findings are
ordered by original start index. Each zero-based interval ends one past its
last participating event. involved_event_count sums these interval widths,
including intervening events and possible overlap between different keys.

Markdown uses N/A for None and percentages with four decimal places for
ratios. JSON retains numeric ratios and nulls. The CLI returns 0 on success
or 2 with a single sanitized diagnostic on input errors.
"""

import argparse
from collections import defaultdict
from itertools import groupby
import json
import math
from pathlib import Path
from statistics import mean, median
import sys


REPLAY = "command_list_replay"
DIRECT = "direct_l0"
LEGACY = "legacy_fallback"
TIERS = (REPLAY, DIRECT, LEGACY)
MODES = ("auto", "replay", "direct")


def _integer(value, minimum):
    return type(value) is int and value >= minimum


def _time(value):
    if type(value) is not int and type(value) is not float:
        return False
    try:
        return value >= 0 and math.isfinite(value)
    except OverflowError:
        return False


def _label(value):
    """Use the same string content as JSON, bypassing custom str and equality methods."""
    return str.__str__(value) if isinstance(value, str) else None


_REQUIRED = {
    "gkey_id": lambda v: _integer(v, 0),
    "qptr": lambda v: _integer(v, 1),
    "mode_requested": lambda v: _label(v) in MODES,
    "tier_executed": lambda v: _label(v) in TIERS,
    "sig_key": lambda v: (
        isinstance(v, (list, tuple)) and len(v) > 0 and all(type(item) is int for item in v)
    ),
    "rebound": lambda v: type(v) is bool,
    "host_us": _time,
    "live_graphs": lambda v: _integer(v, 0),
    "scratch_cached": lambda v: _integer(v, 0),
}


def validate_events(events) -> list[str]:
    """Collect schema errors without formatting input values or exceptions."""
    errors = []
    location = "events"
    try:
        if not isinstance(events, list):
            return ["events: expected list"]
        for index, event in enumerate(events):
            location = f"events[{index}]"
            if not isinstance(event, dict):
                errors.append(f"{location}: expected dict")
                continue
            for field, valid in _REQUIRED.items():
                if field not in event:
                    errors.append(f"{location}.{field}: missing")
                elif not valid(event[field]):
                    errors.append(f"{location}.{field}: invalid")
            if "max_graphs" in event and not _integer(event["max_graphs"], 1):
                errors.append(f"{location}.max_graphs: invalid")
            if "tier_host_us" in event:
                costs = event["tier_host_us"]
                if not isinstance(costs, dict) or any(
                    _label(tier) not in TIERS or not _time(cost)
                    for tier, cost in costs.items()
                ):
                    errors.append(f"{location}.tier_host_us: invalid")
    except Exception:
        # Container subclasses can raise during iteration or lookup.
        errors.append(f"{location}: unreadable")
    return errors


def _signature_groups(events):
    groups = defaultdict(list)
    for index, event in enumerate(events):
        groups[event["gkey_id"]].append((index, tuple(event["sig_key"])))
    return groups


def _periodic_ranges(sequence, max_period, min_cycles):
    """Yield disjoint (start, stop, period) triples in local coordinates.

    For each period cache the first mismatch with the signature one period
    back. As starts advance, each mismatch cursor only moves right. This
    costs O(n * min(max_period, n // min_cycles)) signature comparisons.
    """
    size = len(sequence)
    limit = min(max_period, size // min_cycles)
    mismatch = [0] * (limit + 1)
    start = change = 0
    while start + 2 * min_cycles <= size:
        # A nonconstant first cycle must include the first changed signature.
        change = max(change, start + 1)
        while change < size and sequence[change] == sequence[start]:
            change += 1
        if change == size:
            break
        best_length = best_period = 0
        upper = min(limit, (size - start) // min_cycles)
        for period in range(change - start + 1, upper + 1):
            stop = max(mismatch[period], start + period)
            while stop < size and sequence[stop] == sequence[stop - period]:
                stop += 1
            mismatch[period] = stop
            cycles = (stop - start) // period
            length = cycles * period
            if cycles >= min_cycles and length > best_length:
                best_length = length
                best_period = period
        if best_length:
            yield start, start + best_length, best_period
            start += best_length
        else:
            start += 1


def _findings(groups, max_period, min_cycles):
    findings = []
    for gkey_id, trace in groups.items():
        sequence = [signature for _, signature in trace]
        for start, stop, period in _periodic_ranges(sequence, max_period, min_cycles):
            findings.append({
                "gkey_id": gkey_id,
                "start_index": trace[start][0],
                "end_index": trace[stop - 1][0] + 1,
                "period": period,
                "cycles": (stop - start) // period,
                "repeated_signatures": len(set(sequence[start:start + period])),
            })
    return sorted(findings, key=lambda item: item["start_index"])


def find_periodic_ping_pong(events, *, max_period: int = 4, min_cycles: int = 4) -> list[dict]:
    """Find exact repetitions using only gkey_id and sig_key of each event."""
    if not _integer(max_period, 2) or not _integer(min_cycles, 2):
        raise ValueError("max_period and min_cycles must be integers >= 2")
    return _findings(_signature_groups(events), max_period, min_cycles)


def _run_lengths(groups):
    lengths = []
    for trace in groups.values():
        for _, run in groupby(signature for _, signature in trace):
            lengths.append(sum(1 for _ in run))
    return {
        "segment_count": len(lengths),
        "median_run_length": float(median(lengths)) if lengths else None,
        "max_run_length": max(lengths, default=0),
    }


def _ratio(count, total):
    return count / total if total else None


def _mean(samples):
    return float(mean(samples)) if samples else None


def audit_trace(events, *, warmup_runs: int = 20, max_graphs_default: int = 64) -> dict:
    """Validate the trace, then compute all-run and post-warmup metrics."""
    errors = validate_events(events)
    if errors:
        raise ValueError(errors[0])
    if not _integer(warmup_runs, 0):
        raise ValueError("warmup_runs must be an integer >= 0")
    if not _integer(max_graphs_default, 1):
        raise ValueError("max_graphs_default must be an integer >= 1")

    total = len(events)
    warmup = min(warmup_runs, total)
    steady = total - warmup
    steady_counts = dict.fromkeys(TIERS, 0)
    host_times = {tier: [] for tier in TIERS}
    rebinds = steady_rebinds = 0
    direct_requests = direct_fallbacks = non_direct_fallbacks = 0
    regrets = []
    max_live = max_scratch = graph_violations = scratch_violations = 0

    for index, event in enumerate(events):
        tier = _label(event["tier_executed"])
        host_times[tier].append(event["host_us"])
        rebinds += event["rebound"]
        if index >= warmup:
            steady_counts[tier] += 1
            steady_rebinds += event["rebound"]
        if _label(event["mode_requested"]) == "direct":
            direct_requests += 1
            direct_fallbacks += tier == LEGACY
        else:
            non_direct_fallbacks += tier != REPLAY

        costs = event.get("tier_host_us")
        if costs:
            estimates = {_label(name): float(cost) for name, cost in costs.items()}
            if tier in estimates:
                regrets.append(max(0.0, estimates[tier] - min(estimates.values())))

        limit = event.get("max_graphs", max_graphs_default)
        live = event["live_graphs"]
        scratch = event["scratch_cached"]
        max_live = max(max_live, live)
        max_scratch = max(max_scratch, scratch)
        graph_violations += live > limit
        scratch_violations += scratch > 2 * limit

    non_direct = total - direct_requests
    groups = _signature_groups(events)
    findings = _findings(groups, max_period=4, min_cycles=4)
    return {
        "runs": total,
        "effective_warmup": warmup,
        "steady_state_runs": steady,
        "steady_state": {
            "tier_counts": steady_counts,
            "rebind_ratio": _ratio(steady_rebinds, steady),
            "replay_tier_share": _ratio(steady_counts[REPLAY], steady),
        },
        "all_runs": {
            "tier_counts": {tier: len(times) for tier, times in host_times.items()},
            "rebind_ratio": _ratio(rebinds, total),
            "mean_host_us_by_tier": {tier: _mean(times) for tier, times in host_times.items()},
            "mean_host_us_overall": float(mean(e["host_us"] for e in events)) if total else None,
        },
        "non_direct_requested_runs": non_direct,
        "replay_to_direct_or_legacy_count": non_direct_fallbacks,
        "non_direct_fallback_rate": _ratio(non_direct_fallbacks, non_direct),
        "direct_requested_runs": direct_requests,
        "direct_to_legacy_count": direct_fallbacks,
        "direct_legacy_fallback_rate": _ratio(direct_fallbacks, direct_requests),
        "policy_regret": {
            "sample_count": len(regrets),
            "mean_regret_us": _mean(regrets),
        },
        "graph_bounds": {
            "max_live_graphs_seen": max_live,
            "max_scratch_cached_seen": max_scratch,
            "bound_violation_count": graph_violations,
            "scratch_limit_violation_count": scratch_violations,
        },
        "ping_pong": {
            "finding_count": len(findings),
            "involved_event_count": sum(f["end_index"] - f["start_index"] for f in findings),
            "findings": findings,
        },
        "signature_run_length": _run_lengths(groups),
    }


def _display(value, spec=".4f"):
    return "N/A" if value is None else format(value, spec)


def render_markdown(report: dict) -> str:
    """Render aggregate metrics and original trace intervals without signatures."""
    steady = report["steady_state"]
    all_runs = report["all_runs"]
    regret = report["policy_regret"]
    bounds = report["graph_bounds"]
    runs = report["signature_run_length"]
    ping = report["ping_pong"]
    lines = [
        "# Decode chain trace audit",
        "",
        f"Total runs {report['runs']}, {report['effective_warmup']} warmup, "
        f"{report['steady_state_runs']} steady state",
        "",
        "| Executed tier | All runs | Steady runs | Mean host (us, all) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for tier in TIERS:
        lines.append(
            f"| {tier} | {all_runs['tier_counts'][tier]} | {steady['tier_counts'][tier]} "
            f"| {_display(all_runs['mean_host_us_by_tier'][tier])} |"
        )
    lines.extend([
        "",
        f"- Overall mean host time (us) {_display(all_runs['mean_host_us_overall'])}",
        f"- Rebind ratio {_display(all_runs['rebind_ratio'], '.4%')} overall, "
        f"{_display(steady['rebind_ratio'], '.4%')} in steady state",
        f"- Steady replay share {_display(steady['replay_tier_share'], '.4%')}",
        "",
        "| Fallback | Requests | Fallbacks | Rate |",
        "| --- | ---: | ---: | ---: |",
        f"| Auto/replay to direct or legacy | {report['non_direct_requested_runs']} "
        f"| {report['replay_to_direct_or_legacy_count']} "
        f"| {_display(report['non_direct_fallback_rate'], '.4%')} |",
        f"| Direct to legacy | {report['direct_requested_runs']} "
        f"| {report['direct_to_legacy_count']} "
        f"| {_display(report['direct_legacy_fallback_rate'], '.4%')} |",
        "",
        f"- Mean policy regret (us) {_display(regret['mean_regret_us'])}, "
        f"sample count {regret['sample_count']}",
        f"- Peak live graphs {bounds['max_live_graphs_seen']}, "
        f"limit violations {bounds['bound_violation_count']}",
        f"- Peak cached scratch {bounds['max_scratch_cached_seen']}, "
        f"limit violations {bounds['scratch_limit_violation_count']}",
        f"- Constant signature segments {runs['segment_count']}, "
        f"median length {_display(runs['median_run_length'], '.1f')}, "
        f"maximum {runs['max_run_length']}",
        f"- Ping-pong findings {ping['finding_count']}, "
        f"events in summed intervals {ping['involved_event_count']}",
    ])
    if ping["findings"]:
        lines.extend([
            "",
            "| gkey_id | Start | End (exclusive) | Period | Cycles | Distinct signatures |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for item in ping["findings"]:
            lines.append(
                f"| {item['gkey_id']} | {item['start_index']} | {item['end_index']} "
                f"| {item['period']} | {item['cycles']} | {item['repeated_signatures']} |"
            )
    return "\n".join(lines) + "\n"


def _reject_constant(_):
    # The default decoder accepts NaN and infinities even in unused fields.
    raise ValueError("invalid JSON number")


def _read_events(path):
    with path.open(encoding="utf-8-sig") as stream:
        if path.suffix.lower() == ".jsonl":
            return [json.loads(line, parse_constant=_reject_constant)
                    for line in stream if line.strip()]
        return json.load(stream, parse_constant=_reject_constant)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse diagnostics can include the verbatim argument.
        raise ValueError("invalid arguments")


def main(argv=None) -> int:
    parser = _Parser(description="Audit a decode chain JSON or JSONL trace.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--max-graphs-default", type=int, default=64)
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    problem = "invalid arguments"
    try:
        args = parser.parse_args(argv)
        problem = "cannot read input or invalid JSON"
        events = _read_events(args.input)
        problem = "invalid trace or audit parameters"
        report = audit_trace(events, warmup_runs=args.warmup,
                             max_graphs_default=args.max_graphs_default)
        if args.format == "json":
            print(json.dumps(report, indent=2, allow_nan=False))
        else:
            print(render_markdown(report), end="")
    except (OSError, ValueError, OverflowError, RecursionError):
        print(f"decode audit: {problem}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
