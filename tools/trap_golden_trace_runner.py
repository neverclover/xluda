r"""Run the CPU trap golden vectors against an external JSON Lines replayer.

From the repository root, supply the executable and its arguments as a list.

    from tools.trap_c_golden_vectors import build_golden_scenarios
    from tools.trap_golden_trace_runner import run_harness_subprocess

    cases = build_golden_scenarios()["scenarios"]
    report = run_harness_subprocess(["trap_replay.exe"], cases, timeout_s=30)
    if not report["ok"]:
        print(*report["mismatches"], sep="\n")

Run the CPU tests from the repository root. They use a Python child process
to exercise the pipes, including a 2,048-step trace and a deliberately
shared context that leaks state across scenarios. No C++ build is needed.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_trap_golden_trace_runner.py" -v

Protocol v1 sends one UTF-8 object per line. Start a fresh context named
scenario_name with sticky_policy, trap_return_code and initial_threads.
Escape newlines inside JSON strings. Replies may use LF or CRLF, and the
last record may end at EOF. Blank lines do not count as replies.
Execute ops in order using the operation names in C_OP_MAP. Only trap and
set_last_error take a code. Reply in request order with protocol_version,
returns and snapshots. A trap returns a boolean, sync and error queries
return integers, and set_last_error and reset_context return null. Record
the full model snapshot after each call, with thread_last_errors encoded
as strictly ascending [thread_id, nonzero_error] pairs. Send diagnostics
to stderr and exit with status zero at EOF.

Only inputs cross the pipe. The parent checks the framing of the entire
batch before comparing responses with the stored golden results. A malformed
response fails its scenario. Look up scenario_failures by scenario name for
the affected steps. Comparison distinguishes booleans from integers even
inside thread slots. compared_steps counts every step compared in well-formed
scenarios, including steps with value differences.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import subprocess

from tools.trap_c_golden_vectors import C_OP_MAP, _same_json


PROTOCOL_VERSION = 1
_SNAPSHOTS = "expected_snapshots_after_each_step"
_RETURN_TYPES = {
    "trap": bool,
    "sync": int,
    "get_last_error": int,
    "peek_last_error": int,
    "set_last_error": type(None),
    "reset_context": type(None),
}


def build_trace_request(scenario: dict) -> dict:
    """Project a golden scenario onto the v1 input fields only."""
    if not isinstance(scenario, dict):
        raise ValueError("scenario must be a dict")
    name = scenario.get("name")
    policy = scenario.get("sticky_policy")
    mapping = scenario.get("trap_return_code")
    threads = scenario.get("initial_threads")
    steps = scenario.get("steps")
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a nonempty string")
    if policy not in ("context_sticky", "clear_on_sync"):
        raise ValueError("missing or unknown sticky_policy")
    if type(mapping) is not int or mapping == 0:
        raise ValueError("trap_return_code must be a nonzero int")
    if type(threads) is not int or threads <= 0:
        raise ValueError("initial_threads must be a positive int")
    if not isinstance(steps, list):
        raise ValueError("steps must be a list")

    ops = []
    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError(f"steps[{i}] must be a dict")
        op = step.get("op")
        tid = step.get("thread_id")
        if not isinstance(op, str) or op not in C_OP_MAP:
            raise ValueError(f"steps[{i}].op is missing or unknown")
        if type(tid) is not int:
            raise ValueError(f"steps[{i}].thread_id must be an int")
        item = {"op": op, "thread_id": tid}
        if op in ("trap", "set_last_error"):
            code = step.get("code")
            if type(code) is not int or (op == "trap" and code == 0):
                raise ValueError(f"steps[{i}].code is missing or invalid for {op}")
            item["code"] = code
        ops.append(item)
    return {
        "protocol_version": PROTOCOL_VERSION,
        "scenario_name": name,
        "sticky_policy": policy,
        "trap_return_code": mapping,
        "initial_threads": threads,
        "ops": ops,
    }


def _slot_errors(slots, path: str) -> list[str]:
    if not isinstance(slots, list):
        return [f"{path} must be a list"]
    errors = []
    previous = None
    for i, pair in enumerate(slots):
        if (not isinstance(pair, list) or len(pair) != 2
                or type(pair[0]) is not int or type(pair[1]) is not int):
            errors.append(f"{path}[{i}] must be a pair of integers")
            continue
        tid, code = pair
        if previous is not None and tid <= previous:
            errors.append(f"{path}[{i}] thread IDs must be strictly increasing")
        if code == 0:
            errors.append(f"{path}[{i}] error must be nonzero")
        previous = tid
    return errors


def _snapshot_errors(state, expected, path: str) -> list[str]:
    if not isinstance(state, dict):
        return [f"{path} must be an object"]
    if not isinstance(expected, dict):
        return [f"{path} has no golden snapshot object"]
    errors = []
    if state.keys() - expected.keys():
        errors.append(f"{path} has unexpected fields")
    # The golden snapshot supplies the field names and scalar types. Slot
    # counts may differ even when both lists are correctly normalized.
    for key, value in expected.items():
        if key not in state:
            errors.append(f"{path}.{key} is missing")
        elif key == "thread_last_errors":
            errors.extend(_slot_errors(state[key], f"{path}.{key}"))
        elif type(state[key]) is not type(value):
            errors.append(
                f"{path}.{key} expected {type(value).__name__}, got {type(state[key]).__name__}"
            )
    return errors


def validate_trace_response(resp: dict, scenario: dict) -> list[str]:
    """Check the wire types and shape without comparing result values."""
    if not isinstance(resp, dict):
        return ["response must be an object"]
    if not isinstance(scenario, dict) or not isinstance(scenario.get("steps"), list):
        return ["scenario.steps must be a list"]
    steps = scenario["steps"]
    expected = scenario.get(_SNAPSHOTS)
    if not isinstance(expected, list) or len(expected) != len(steps):
        return [f"scenario.{_SNAPSHOTS} must have one entry per step"]

    errors = []
    version = resp.get("protocol_version")
    if type(version) is not int or version != PROTOCOL_VERSION:
        errors.append(f"protocol_version must be the integer {PROTOCOL_VERSION}")
    for field in ("returns", "snapshots"):
        values = resp.get(field)
        if not isinstance(values, list):
            errors.append(f"{field} must be a list")
        elif len(values) != len(steps):
            errors.append(f"{field} length expected {len(steps)}, got {len(values)}")
    if errors:
        return errors

    for i, step in enumerate(steps):
        op = step.get("op") if isinstance(step, dict) else None
        if not isinstance(op, str) or op not in _RETURN_TYPES:
            errors.append(f"steps[{i}].op is missing or unknown")
            continue
        actual = resp["returns"][i]
        required = _RETURN_TYPES[op]
        if type(actual) is not required:
            errors.append(
                f"returns[{i}] ({op}) expected {required.__name__}, got {type(actual).__name__}"
            )
        errors.extend(_snapshot_errors(resp["snapshots"][i], expected[i], f"snapshots[{i}] ({op})"))
    return errors


def _compare_trace(resp: dict, scenario: dict) -> tuple[int, list[str]]:
    errors = validate_trace_response(resp, scenario)
    if errors:
        return 0, errors
    steps = scenario["steps"]
    expected_returns = scenario.get("expected_returns")
    if not isinstance(expected_returns, list) or len(expected_returns) != len(steps):
        return 0, ["scenario.expected_returns must have one entry per step"]
    for i, step in enumerate(steps):
        op = step["op"]
        expected, actual = expected_returns[i], resp["returns"][i]
        if not _same_json(actual, expected):
            errors.append(f"returns[{i}] ({op}) expected {expected!r}, got {actual!r}")
        for key, expected in scenario[_SNAPSHOTS][i].items():
            actual = resp["snapshots"][i][key]
            if not _same_json(actual, expected):
                errors.append(f"snapshots[{i}].{key} ({op}) expected {expected!r}, got {actual!r}")
    return len(steps), errors


def compare_trace_to_expected(resp: dict, scenario: dict) -> list[str]:
    """Return validation errors or all indexed return and snapshot differences."""
    return _compare_trace(resp, scenario)[1]


def encode_requests_jsonl(requests: list[dict]) -> bytes:
    """Encode one compact UTF-8 object per LF-terminated line."""
    if not isinstance(requests, list) or not all(isinstance(r, dict) for r in requests):
        raise ValueError("requests must be a list of objects")
    return "".join(
        json.dumps(r, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        for r in requests
    ).encode("utf-8")


def _reject_constant(value: str):
    raise ValueError("nonfinite JSON constant")


def decode_responses_jsonl(raw: bytes, expected_count: int) -> list[dict]:
    """Decode a complete batch. Protocol errors never quote the input."""
    if type(expected_count) is not int or expected_count < 0:
        raise ValueError("expected_count must be a nonnegative int")
    if not isinstance(raw, bytes):
        raise ValueError("response stream must be bytes")
    responses = []
    for number, line in enumerate(raw.split(b"\n"), 1):
        if not line.strip(b" \t\r"):
            continue
        try:
            response = json.loads(line.decode("utf-8"), parse_constant=_reject_constant)
        except UnicodeDecodeError:
            raise ValueError(f"response line {number} is not UTF-8") from None
        except (ValueError, RecursionError):
            raise ValueError(f"invalid JSON on response line {number}") from None
        if not isinstance(response, dict):
            raise ValueError(f"response line {number} must be a JSON object")
        responses.append(response)
    if len(responses) != expected_count:
        raise ValueError(f"response line count expected {expected_count}, got {len(responses)}")
    return responses


def run_harness_subprocess(
    executable_argv: list[str], scenarios: list[dict], *, timeout_s: float = 30.0
) -> dict:
    """Run a single replayer process and collect batch and per-scenario failures."""
    requests = [build_trace_request(scenario) for scenario in scenarios]
    payload = encode_requests_jsonl(requests)
    mismatches = []
    failures = {}
    report = {
        "ok": False,
        "total_steps": sum(len(request["ops"]) for request in requests),
        "compared_steps": 0,
        "mismatches": mismatches,
        "scenario_failures": failures,
        "returncode": None,
        "stderr_tail": "",
    }
    try:
        proc = subprocess.Popen(
            executable_argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
    except (OSError, ValueError, IndexError) as exc:
        # Launch exceptions can contain the command line.
        mismatches.append(f"harness launch failed ({type(exc).__name__})")
        return report

    # On Windows communicate() can block writing stdin before its own timed
    # waits begin. Apply the deadline to the whole exchange, including writes.
    with proc, ThreadPoolExecutor(max_workers=1) as pool:
        exchange = pool.submit(proc.communicate, payload)
        try:
            stdout, stderr = exchange.result(timeout=timeout_s)
        except TimeoutError:
            proc.kill()
            proc.wait()
            stdout, stderr = exchange.result()
            mismatches.append(f"harness timeout after {timeout_s} seconds")
    report["returncode"] = proc.returncode
    report["stderr_tail"] = stderr.decode("utf-8", errors="replace")[-2000:]
    if proc.returncode and not mismatches:
        mismatches.append(f"harness exited with returncode {proc.returncode}")
    if mismatches:
        return report

    try:
        responses = decode_responses_jsonl(stdout, len(scenarios))
    except ValueError as exc:
        mismatches.append(str(exc))
        return report
    for scenario, response in zip(scenarios, responses, strict=True):
        compared, errors = _compare_trace(response, scenario)
        report["compared_steps"] += compared
        if errors:
            name = scenario["name"]
            failures.setdefault(name, []).extend(errors)
            mismatches.extend(f"{name} {error}" for error in errors)
    report["ok"] = not mismatches
    return report
