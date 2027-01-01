"""Check a CPU cache harness against the golden LRU and module retry traces.

From the repository root, pass the native program and its arguments as a list.

    from tools.cache_c_golden_vectors import (
        build_lru_trace_scenarios, build_retry_trace_scenarios,
    )
    from tools.cache_golden_trace_runner import run_cache_harness_subprocess

    report = run_cache_harness_subprocess(
        ["cache_harness.exe"], build_lru_trace_scenarios(), build_retry_trace_scenarios(),
        timeout_s=30.0,
    )
    if not report["ok"]:
        print(report["returncode"], report["stderr_tail"])
        print(report["lru_errors"], report["retry_errors"])

Protocol 1 uses one process and two UTF-8 JSON Lines in each direction. Read
the LRU request first, then retry, then EOF. Each line carries kind,
protocol_version and scenarios. The request builders validate the golden
documents by replay and send only inputs. Start with fresh state per scenario.
Write exactly two response lines in the same order. Each has protocol_version
and results in request order. Send diagnostics only to stderr.

An LRU result has name, expected_states (the harness's own snapshots of
return_value, mru_to_lru and stats after each op) and final_stats. A retry
result has name and actual, using all seven fields of the golden expected
object. Comparisons use zero-based indices and distinguish JSON types,
including booleans and integers. Direct comparators take validated traces.
Retry diagnostics are limited to 20 per scenario, including duplicates.

The runner keeps the last 4096 characters of stderr. Nonzero exits and
timeouts fail both checks. The runner still checks the received lines and
reports missing responses. On timeout it kills and reaps the child before
returning. A launch failure or timeout sets returncode to None.

Run the CPU-only suite from the repository root. Its Python child replays
the requests with the cache model, so no native executable or GPU is needed.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_cache_golden_trace_runner.py" -v
"""

import json
import subprocess
import threading
from copy import deepcopy
from itertools import islice

from tools.cache_c_golden_vectors import (
    build_lru_trace_scenarios,
    build_retry_trace_scenarios,
    validate_cache_traces,
)

CACHE_HARNESS_PROTOCOL = 1


def _request(kind, doc, fields):
    # The public validator checks a pair. Supply a known-good companion so
    # single-document callers get the same schema and replay checks.
    if kind == "lru":
        errors = validate_cache_traces(doc, build_retry_trace_scenarios())
    else:
        errors = validate_cache_traces(build_lru_trace_scenarios(random_count=0), doc)
    if errors:
        raise ValueError("\n".join(errors))
    return {
        "kind": kind,
        "protocol_version": CACHE_HARNESS_PROTOCOL,
        "scenarios": [
            {key: deepcopy(case[key]) for key in fields} for case in doc["scenarios"]
        ],
    }


def build_lru_harness_request(lru_doc: dict) -> dict:
    """Validate the LRU trace and copy only the harness inputs."""
    return _request("lru", lru_doc, ("name", "capacity", "evict_count", "ops"))


def build_retry_harness_request(retry_doc: dict) -> dict:
    """Validate the retry trace and copy only the harness inputs."""
    return _request("retry", retry_doc, (
        "name", "cache_key", "initial_cache", "compile_outputs", "loader_script",
        "recoverable_codes",
    ))


def _extra_fields(actual, fields, path):
    for key in actual:
        if type(key) is not str or key not in fields:
            yield f"{path} unexpected field {key!r}"


def _differences(actual, expected, path):
    """Yield individual differences lazily so a noisy case can be cut off."""
    if type(actual) is not type(expected):
        yield f"{path} expected {type(expected).__name__}, got {type(actual).__name__}"
    elif type(expected) is dict:
        for key, value in expected.items():
            if key not in actual:
                yield f"{path}.{key} missing"
            else:
                yield from _differences(actual[key], value, f"{path}.{key}")
        yield from _extra_fields(actual, expected, path)
    elif type(expected) is list:
        if len(actual) != len(expected):
            yield f"{path} expected length {len(expected)}, got {len(actual)}"
        for i, (got, want) in enumerate(zip(actual, expected)):
            yield from _differences(got, want, f"{path}[{i}]")
    elif actual != expected:
        yield f"{path} expected {expected!r}, got {actual!r}"


def _lru_differences(result, case, path):
    states = case["expected_states"]
    actual = result.get("expected_states")
    fields = {"name", "expected_states", "final_stats"}
    yield from _extra_fields(result, fields, f"{path} step[0]")
    if type(actual) is not list:
        yield f"{path} step[0] expected_states must be a list"
    else:
        for i, (got, want) in enumerate(zip(actual, states)):
            yield from _differences(got, want, f"{path} step[{i}] expected_states[{i}]")
        if len(actual) != len(states):
            i = min(len(actual), len(states))
            yield f"{path} step[{i}] expected_states length {len(actual)}, expected {len(states)}"
    yield from _differences(result.get("final_stats"), case["final_stats"],
                            f"{path} step[{len(states) - 1}] final_stats")


def _compare_response(resp, doc, kind):
    if type(resp) is not dict:
        return [f"{kind} response must be an object"]
    errors = list(_extra_fields(resp, {"protocol_version", "results"}, kind))
    errors.extend(_differences(resp.get("protocol_version"), CACHE_HARNESS_PROTOCOL,
                               f"{kind}.protocol_version"))
    results = resp.get("results")
    if type(results) is not list:
        return errors + [f"{kind}.results must be a list"]

    cases = doc["scenarios"]
    positions = {case["name"]: i for i, case in enumerate(cases)}
    seen = set()
    start = " step[0]" if kind == "lru" else ""
    remaining = {}

    def record(name, differences):
        # Repeated results for one name share the same diagnostic limit.
        if kind == "retry":
            limit = remaining.get(name, 20)
            differences = list(islice(differences, limit))
            remaining[name] = limit - len(differences)
        errors.extend(differences)

    for i, result in enumerate(results):
        name = result.get("name") if type(result) is dict else None
        path = f"{kind}.results[{i}]"
        if type(name) is not str:
            wanted = cases[i]["name"] if i < len(cases) else None
            errors.append(f"{path}{start} invalid scenario name, expected {wanted!r}")
            continue
        if name not in positions or name in seen:
            reason = "duplicate" if name in seen else "unexpected"
            record(name, [f"{path} {reason} scenario {name!r}{start}"])
            continue
        seen.add(name)
        path += f" {name!r}"
        index = positions[name]
        case = cases[index]
        if index != i:
            record(name, [f"{path}{start} out of order, expected index {index}"])
        if kind == "lru":
            errors.extend(_lru_differences(result, case, path))
        else:
            expected = {"name": name, "actual": case["expected"]}
            record(name, _differences(result, expected, path))

    for name, index in positions.items():
        if name not in seen:
            errors.append(f"{kind}.results[{index}] missing scenario {name!r}{start}")
    return errors


def compare_lru_harness_response(resp: dict, lru_doc: dict) -> list[str]:
    """Check each LRU snapshot and the separate final counters."""
    return _compare_response(resp, lru_doc, "lru")


def compare_retry_harness_response(resp: dict, retry_doc: dict) -> list[str]:
    """Check every retry outcome, reporting up to 20 differences per case."""
    return _compare_response(resp, retry_doc, "retry")


def validate_cache_harness_responses(
    lru_resp: dict, retry_resp: dict, lru_doc: dict, retry_doc: dict
) -> dict:
    """Collect discrepancies from both harness responses independently."""
    lru = compare_lru_harness_response(lru_resp, lru_doc)
    retry = compare_retry_harness_response(retry_resp, retry_doc)
    return {"ok": not (lru or retry), "lru_errors": lru, "retry_errors": retry}


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def _check_line(lines, index, kind, compare, doc):
    if index >= len(lines):
        return [f"{kind} missing response line"]
    try:
        resp = json.loads(lines[index].decode("utf-8"), object_pairs_hook=_unique_object)
    except (ValueError, RecursionError) as exc:
        return [f"{kind} invalid JSON on stdout line {index + 1} ({exc})"]
    return compare(resp, doc)


def run_cache_harness_subprocess(
    executable_argv: list[str], lru_doc: dict, retry_doc: dict, *, timeout_s: float = 30.0
) -> dict:
    """Run one harness with a deadline covering pipe writes, reads and exit."""
    if not executable_argv or not 0 < timeout_s <= threading.TIMEOUT_MAX:
        raise ValueError("expected a nonempty command and a positive finite timeout")
    requests = (build_lru_harness_request(lru_doc), build_retry_harness_request(retry_doc))
    payload = "".join(json.dumps(obj, ensure_ascii=False) + "\n" for obj in requests)
    report = {"ok": False, "lru_errors": [], "retry_errors": [],
              "returncode": None, "stderr_tail": ""}

    def failure(message):
        report["lru_errors"].append(message)
        report["retry_errors"].append(message)
        return report

    try:
        proc = subprocess.Popen(executable_argv, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as exc:
        return failure(f"harness launch failed ({exc})")

    # On Windows communicate() can block writing a large trace to a child
    # that never reads stdin. A timer can kill it even during that write.
    timed_out = False

    def expire():
        nonlocal timed_out
        if proc.poll() is None:
            timed_out = True
            proc.kill()

    with proc:
        timer = threading.Timer(timeout_s, expire)
        timer.start()
        try:
            stdout, stderr = proc.communicate(payload.encode("utf-8"))
        finally:
            timer.cancel()
            timer.join()

    report["stderr_tail"] = stderr.decode("utf-8", errors="replace")[-4096:]
    # communicate() drains the pipes after the timer kills the child. Keep
    # any response already written, alongside the reason the run failed.
    if timed_out:
        failure(f"harness timeout after {timeout_s}s")
    else:
        report["returncode"] = proc.returncode
    lines = stdout.split(b"\n")
    if not lines[-1]:
        lines.pop()
    report["lru_errors"].extend(
        _check_line(lines, 0, "lru", compare_lru_harness_response, lru_doc)
    )
    report["retry_errors"].extend(
        _check_line(lines, 1, "retry", compare_retry_harness_response, retry_doc)
    )
    if len(lines) > 2:
        failure(f"expected two stdout lines, got {len(lines)}")
    if report["returncode"]:
        failure(f"harness exited with returncode {proc.returncode}")
    report["ok"] = not (report["lru_errors"] or report["retry_errors"])
    return report
