"""Generate and verify CPU-only PTX trap vectors for a C++17 test.

From the repository root, print the default JSON or the embeddable header
to stdout with either command below. For compilers with a small string
literal limit, load the JSON at runtime or embed a subset of scenarios.

    python -B -X utf8 -m tools.trap_c_golden_vectors
    python -B -X utf8 -c "from tools.trap_c_golden_vectors import render_cpp_header_stub; print(render_cpp_header_stub())"

For a larger corpus, call build_golden_scenarios(num_random_scenarios=50,
seed=20270102) and pass the result to validate_golden_document. An empty
error list means every recorded result and snapshot matches the model.
Use render_json(document).encode("utf-8") for reproducible bytes without a
trailing newline. Both renderers reject nonfinite numbers. The header needs
an ASCII identifier that is not a C++17 keyword and a JSON payload without
the fixed closing sequence )XLUDA_JSON".

Run the vector boundary tests or the complete CPU trap suite from the root.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_trap_c_golden_vectors.py" -v -k BoundaryAndStressTests
    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_trap*.py" -v

Schema v1 uses one fresh context per scenario. Use name as context_id,
initial_threads as the initial slot count, and the scenario's sticky_policy
and trap_return_code for initialization. The document's trap_return_code
is the default mapping. Replay steps in order using C_OP_MAP. Every step
has an integer thread_id, ignored by reset_context. Only trap (the model's
device_trap) and set_last_error take a code.

At index i compare the result with expected_returns[i] and the state after
the call with expected_snapshots_after_each_step[i]. A trap returns a
boolean, sync and error queries return integers, and void calls return null.
Snapshots use the model's fields with sorted integer pairs for thread slots
(see NORMALIZE_NOTE). expected_final_snapshot is a detached final reading.
validate_golden_document replays from scratch without trusting stored state.
"""

import json
import random
import re


SCHEMA_VERSION = 1
C_OP_MAP = {
    "trap": "a770_test_inject_trap",
    "sync": "cuCtxSynchronize_or_streamSync",
    "get_last_error": "cudaGetLastError",
    "peek_last_error": "cudaPeekAtLastError",
    "set_last_error": "cudaTestSetLastError",
    "reset_context": "cuDevicePrimaryCtxReset",
}
NORMALIZE_NOTE = (
    "thread_last_errors is [[tid, val], ...] in ascending integer thread ID "
    "order, omitting zero slots. JSON object keys would turn IDs into strings."
)

_DEFAULT_CODE = 710
_THREADS = 4
_POLICIES = ("context_sticky", "clear_on_sync")
_CPP17_KEYWORDS = frozenset("""
    alignas alignof and and_eq asm auto bitand bitor bool break case catch char
    char16_t char32_t class compl const constexpr const_cast continue decltype
    default delete do double dynamic_cast else enum explicit export extern false
    float for friend goto if inline int long mutable namespace new noexcept not
    not_eq nullptr operator or or_eq private protected public register
    reinterpret_cast return short signed sizeof static static_assert static_cast
    struct switch template this thread_local throw true try typedef typeid
    typename union unsigned using virtual void volatile wchar_t while xor xor_eq
""".split())


def _snapshot(model) -> dict:
    state = model.snapshot()
    slots = state["thread_last_errors"]
    state["thread_last_errors"] = [[tid, slots[tid]] for tid in sorted(slots)]
    return state


def _replay(scenario: dict) -> dict:
    if __name__ == "__main__" and not __package__:
        # Direct script execution puts tools/ itself on the import path.
        from trap_flag_context_model import TrapContextModel
    else:
        from tools.trap_flag_context_model import TrapContextModel

    model = TrapContextModel(
        scenario["name"],
        sticky_policy=scenario["sticky_policy"],
        trap_return_code=scenario["trap_return_code"],
    )
    returns = []
    snapshots = []
    for step in scenario["steps"]:
        tid = step["thread_id"]
        match step["op"]:
            case "trap":
                result = model.device_trap(step["code"], thread_id=tid)
            case "sync":
                result = model.sync(thread_id=tid)
            case "get_last_error":
                result = model.get_last_error(tid)
            case "peek_last_error":
                result = model.peek_last_error(tid)
            case "set_last_error":
                result = model.set_last_error(step["code"], tid)
            case "reset_context":
                result = model.reset_context()
            case _:
                raise ValueError("unknown trap vector operation")
        returns.append(result)
        snapshots.append(_snapshot(model))
    return {
        "expected_returns": returns,
        "expected_snapshots_after_each_step": snapshots,
        "expected_final_snapshot": _snapshot(model),
    }


def _step(op: str, thread_id: int, code: int | None = None) -> dict:
    step = {"op": op, "thread_id": thread_id}
    if code is not None:
        step["code"] = code
    return step


def _scenario(name, steps, *, sticky_policy="context_sticky", trap_return_code=_DEFAULT_CODE):
    scenario = {
        "name": name,
        "sticky_policy": sticky_policy,
        "trap_return_code": trap_return_code,
        "initial_threads": _THREADS,
        "steps": steps,
    }
    scenario.update(_replay(scenario))
    return scenario


def _hand_scenarios() -> list[dict]:
    return [
        _scenario("hand_first_writer", [
            _step("trap", 3, 17),
            _step("trap", 1, 29),
            _step("trap", 0, 17),
            _step("peek_last_error", 1),
            _step("sync", 2),
        ]),
        _scenario("hand_cross_thread_sticky", [
            _step("trap", 1, 31),
            _step("get_last_error", 2),
            _step("peek_last_error", 1),
            _step("get_last_error", 1),
            _step("sync", 2),
            _step("peek_last_error", 1),
            _step("sync", 1),
        ]),
        _scenario("hand_clear_on_sync", [
            _step("trap", 0, 11),
            _step("sync", 1),
            _step("sync", 0),
            _step("get_last_error", 0),
            _step("trap", 2, 47),
            _step("sync", 3),
            _step("sync", 3),
        ], sticky_policy="clear_on_sync", trap_return_code=83),
        _scenario("hand_reset_twice", [
            _step("trap", 1, 13),
            _step("set_last_error", 2, -9),
            _step("sync", 0),
            _step("reset_context", 2),
            _step("reset_context", 3),
            _step("sync", 1),
            _step("get_last_error", 2),
            _step("peek_last_error", 1),
        ]),
        _scenario("hand_negative_code", [
            _step("trap", 2, -12),
            _step("trap", 3, 21),
            _step("sync", 0),
            _step("get_last_error", 3),
        ], trap_return_code=-83),
        _scenario("hand_set_after_trap", [
            _step("trap", 0, 19),
            _step("set_last_error", 0, 7),
            _step("peek_last_error", 0),
            _step("sync", 1),
            _step("set_last_error", 0, 0),
            _step("get_last_error", 0),
            _step("sync", 0),
        ]),
    ]


def _random_steps(rng: random.Random) -> list[dict]:
    # Reserve one occurrence of each operation before shuffling the trace.
    ops = list(C_OP_MAP)
    sequence = ops + rng.choices(ops, k=rng.randint(30, 80) - len(ops))
    rng.shuffle(sequence)
    steps = []
    for op in sequence:
        tid = rng.randrange(_THREADS)
        if op == "trap":
            steps.append(_step(op, tid, rng.choice((-17, -3, 1, 11, 23))))
        elif op == "set_last_error":
            steps.append(_step(op, tid, rng.choice((-8, 0, 5, 42))))
        else:
            steps.append(_step(op, tid))
    return steps


def build_golden_scenarios(
    *, num_random_scenarios: int = 12, seed: int = 20270102
) -> dict:
    """Build independent traces without consuming the global random stream."""
    if type(num_random_scenarios) is not int or num_random_scenarios < 0:
        raise ValueError("num_random_scenarios must be a nonnegative int")
    if type(seed) is not int:
        raise ValueError("seed must be an int")
    rng = random.Random(seed)
    scenarios = _hand_scenarios()
    for i in range(num_random_scenarios):
        scenarios.append(_scenario(
            f"rand_{seed}_{i}",
            _random_steps(rng),
            sticky_policy=_POLICIES[i % len(_POLICIES)],
        ))
    return {
        "schema_version": SCHEMA_VERSION,
        "trap_return_code": _DEFAULT_CODE,
        "scenarios": scenarios,
    }


def render_json(document: dict | None = None) -> str:
    """Render stable ASCII JSON, with no trailing newline."""
    if document is None:
        document = build_golden_scenarios()
    return json.dumps(document, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False)


def render_cpp_header_stub(
    var_name: str = "kTrapGoldenJson", document: dict | None = None
) -> str:
    """Embed exactly render_json(document) in one C++ raw string."""
    if not issubclass(type(var_name), str):
        raise ValueError("var_name must be a string")
    # A string enum can format as its qualified name instead of its value.
    var_name = str.__str__(var_name)
    if var_name in _CPP17_KEYWORDS or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", var_name):
        raise ValueError("var_name must be a C++17 identifier")
    payload = render_json(document)
    if ')XLUDA_JSON"' in payload:
        raise ValueError("JSON contains the C++ raw string closing delimiter")
    return (
        "#pragma once\n"
        "// Generated by tools/trap_c_golden_vectors.py. Do not edit.\n"
        f'inline const char {var_name}[] = R"XLUDA_JSON({payload})XLUDA_JSON";\n'
    )


def _same_json(actual, expected) -> bool:
    """Keep booleans, integers and floating-point numbers distinct at any depth."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _same_json(actual[k], v) for k, v in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _same_json(a, b) for a, b in zip(actual, expected)
        )
    return actual == expected


def _nonzero_int(value) -> bool:
    return type(value) is int and value != 0


def _step_errors(step, path: str) -> list[str]:
    if not isinstance(step, dict):
        return [f"{path} must be an object"]
    errors = []
    op = step.get("op")
    if not isinstance(op, str) or op not in C_OP_MAP:
        errors.append(f"{path}.op is unknown")
    if type(step.get("thread_id")) is not int:
        errors.append(f"{path}.thread_id must be an int")
    if op == "trap":
        if not _nonzero_int(step.get("code")):
            errors.append(f"{path}.code must be a nonzero int")
    elif op == "set_last_error":
        if type(step.get("code")) is not int:
            errors.append(f"{path}.code must be an int")
    elif "code" in step:
        errors.append(f"{path}.code is unexpected for this operation")
    return errors


def _scenario_errors(scenario: dict, path: str) -> list[str]:
    errors = []
    if scenario.get("sticky_policy") not in _POLICIES:
        errors.append(f"{path}.sticky_policy is unknown")
    if not _nonzero_int(scenario.get("trap_return_code")):
        errors.append(f"{path}.trap_return_code must be a nonzero int")
    count = scenario.get("initial_threads")
    if type(count) is not int or count <= 0:
        errors.append(f"{path}.initial_threads must be a positive int")
    steps = scenario.get("steps")
    if not isinstance(steps, list):
        return errors + [f"{path}.steps must be an array"]
    for i, step in enumerate(steps):
        errors.extend(_step_errors(step, f"{path}.steps[{i}]"))
    for key in ("expected_returns", "expected_snapshots_after_each_step"):
        values = scenario.get(key)
        if not isinstance(values, list) or len(values) != len(steps):
            errors.append(f"{path}.{key} must have one entry per step")
    if errors:
        return errors

    oracle = _replay(scenario)
    for key in ("expected_returns", "expected_snapshots_after_each_step"):
        for i, expected in enumerate(oracle[key]):
            if not _same_json(scenario[key][i], expected):
                errors.append(f"{path}.{key}[{i}] differs from model replay")
    if not _same_json(scenario.get("expected_final_snapshot"), oracle["expected_final_snapshot"]):
        errors.append(f"{path}.expected_final_snapshot differs from model replay")
    return errors


def validate_golden_document(doc: dict) -> list[str]:
    """Return indexed schema and replay errors without modifying the input."""
    if not isinstance(doc, dict):
        return ["document must be an object"]
    errors = []
    if not _same_json(doc.get("schema_version"), SCHEMA_VERSION):
        errors.append(f"schema_version must be {SCHEMA_VERSION}")
    if not _nonzero_int(doc.get("trap_return_code")):
        errors.append("trap_return_code must be a nonzero int")
    scenarios = doc.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        return errors + ["scenarios must be a nonempty array"]
    names = set()
    for i, scenario in enumerate(scenarios):
        path = f"scenarios[{i}]"
        if not isinstance(scenario, dict):
            errors.append(f"{path} must be an object")
            continue
        name = scenario.get("name")
        if not isinstance(name, str) or not name:
            errors.append(f"{path}.name must be a nonempty string")
            continue
        if name in names:
            errors.append(f"{path}.name is a duplicate of {name!r}")
        names.add(name)
        errors.extend(_scenario_errors(scenario, path))
    return errors


if __name__ == "__main__":
    print(render_json())
