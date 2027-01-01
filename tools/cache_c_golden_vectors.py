"""CPU-only JSON vectors for NVRTC ptx_cache and .a770bin module loading.

From the repository root, use Python 3.13 with the standard library alone.

    >>> import json
    >>> lru = build_lru_trace_scenarios(seed=77, random_count=10)
    >>> retry = build_retry_trace_scenarios()
    >>> validate_cache_traces(lru, retry)
    []
    >>> lru_json, retry_json = json.dumps(lru), json.dumps(retry)

The seven fixed scenarios always precede the random ones. random_steps is a
positive integer, defaulting to 120. These settings reproduce the 30 traces
that TraceBoundaryTests checks against an independent list/dict simulation.

    >>> stress = build_lru_trace_scenarios(seed=999, random_count=30, random_steps=200)
    >>> validate_cache_traces(stress, retry)
    []

Each JSON document contains schema_version and an array of named scenarios.
A C++ runner starts a fresh cache per scenario. Apply ops in order and compare
after each step with expected_states at the same index. Each state has exactly
return_value (get text or null, contains boolean, otherwise null), mru_to_lru
and stats. stats includes size and the model's cumulative integer counters.
Only put supplies value. clear uses an empty key. Compare final_stats after
the last operation.

Retry images are UTF-8 text on the wire and bytes in the model. Consume
compile_outputs and loader_script in call order, once per callback. "OK"
returns a handle and {"error_code": n} raises ModuleLoadError(n). Each load
sequence makes one or two calls. Only a recoverable first error triggers a
recompile, on a hit or a miss. Compare loader_received_inputs in order even
on failure. A call beyond the last loader action raises
ValueError("loader_script exhausted") during replay. validate_cache_traces
reports this, exhausted compile outputs and unused entries as errors.

Validation replays the supplied inputs with new model instances, checking
JSON types and values. All strings must encode as UTF-8, even values evicted
before a read. Run the examples and all vector tests from the repository root.
Use the broader test_cache*.py pattern to include both fingerprint suites.

    python -B -X utf8 -m doctest tools/cache_c_golden_vectors.py
    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_cache_c_golden_vectors.py" -v
    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_cache*.py" -v
"""

import random

from tools.cache_fingerprint_retry_model import (
    BoundedLruCache,
    ModuleLoadError,
    load_module_with_retry,
)

LRU_TRACE_SCHEMA = 1
RETRY_TRACE_SCHEMA = 1


def _check_fields(obj, fields, path):
    if type(obj) is not dict or obj.keys() != fields:
        raise ValueError(f"{path} must have exactly {sorted(fields)}")


def _utf8(text, path):
    # Python's JSON decoder accepts isolated surrogates that cannot cross the wire.
    if type(text) is not str:
        raise ValueError(f"{path} must be a string")
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{path} must be valid UTF-8 text") from exc


def _replay_lru(scenario):
    cache = BoundedLruCache(scenario["capacity"], scenario["evict_count"])
    ops = scenario["ops"]
    if type(ops) is not list or not ops:
        raise ValueError("ops must be a nonempty array")

    states = []
    for i, step in enumerate(ops):
        op = step.get("op") if type(step) is dict else None
        if op not in ("put", "get", "contains", "clear"):
            raise ValueError(f"ops[{i}].op is invalid")
        fields = {"op", "key", "value"} if op == "put" else {"op", "key"}
        _check_fields(step, fields, f"ops[{i}]")
        key = step["key"]
        _utf8(key, f"ops[{i}].key")
        if op == "clear" and key != "":
            raise ValueError(f"ops[{i}].key is invalid")

        result = None
        if op == "put":
            _utf8(step["value"], f"ops[{i}].value")
            cache.put(key, step["value"])
        elif op == "get":
            result = cache.get(key)
        elif op == "contains":
            result = cache.contains(key)
        else:
            cache.clear()
        states.append({
            "return_value": result,
            "mru_to_lru": cache.keys_mru_to_lru(),
            "stats": cache.stats(),
        })
    return {"expected_states": states, "final_stats": cache.stats()}


def _put(key, value):
    return {"op": "put", "key": key, "value": value}


def _get(key):
    return {"op": "get", "key": key}


def build_lru_trace_scenarios(
    *, seed: int = 77, random_count: int = 10, random_steps: int = 120
) -> dict:
    """Build seven boundary cases followed by reproducible random traces."""
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(random_count) is not int or random_count < 0:
        raise ValueError("random_count must be a nonnegative integer")
    if type(random_steps) is not int or random_steps < 1:
        raise ValueError("random_steps must be a positive integer")

    scenarios = []

    def add(name, capacity, evict_count, ops):
        case = dict(name=name, capacity=capacity, evict_count=evict_count, ops=ops)
        case.update(_replay_lru(case))
        scenarios.append(case)

    add("capacity_one", 1, 1, [
        _put("a", "1"), _put("b", "2"), _put("c", "3"), _get("b"), _get("c"),
    ])
    add("batch_evict_three", 5, 3, [
        *[_put(k, k) for k in "abcde"], _get("a"), _put("f", "6"), _get("d"),
    ])
    add("get_promotes", 2, 1, [
        _put("a", "1"), _put("b", "2"), _get("a"), _put("c", "3"), _get("b"),
    ])
    add("overwrite_at_capacity", 2, 1, [
        _put("a", "old"), _put("b", "2"), _put("a", "new"), _put("c", "3"), _get("a"),
    ])
    add("contains_observes", 2, 1, [
        _put("a", "1"), _put("b", "2"), {"op": "contains", "key": "a"},
        {"op": "contains", "key": "c"}, _put("c", "3"),
    ])
    add("clear_keeps_stats", 2, 1, [
        _put("a", "1"), _put("b", "2"), _get("a"), _get("x"), _put("c", "3"),
        {"op": "clear", "key": ""}, _get("a"), _put("a", "fresh"), _get("a"),
    ])
    # The first overflow at 257 drops k0 through k63. Probe both sides of the cut.
    scan = [_put(f"k{i}", f"v{i}") for i in range(300)]
    add("scan_300", 256, 64, scan + [_get("k63"), _get("k64"), _get("k299")])

    rng = random.Random(seed)
    for index in range(random_count):
        capacity = rng.randint(5, 10)
        evict_count = rng.randint(1, 3)
        ops = []
        actions = rng.choices(
            ("put", "get", "contains", "clear"), (45, 39, 15, 1), k=random_steps
        )
        for i, action in enumerate(actions):
            key = "" if action == "clear" else rng.choice("abcdefghijkl")
            ops.append(_put(key, f"v{i}") if action == "put" else {"op": action, "key": key})
        add(f"random_{index:02d}", capacity, evict_count, ops)
    return {"schema_version": LRU_TRACE_SCHEMA, "scenarios": scenarios}


def _replay_retry(scenario):
    initial = scenario["initial_cache"]
    key = scenario["cache_key"]
    outputs = scenario["compile_outputs"]
    script = scenario["loader_script"]
    codes = scenario["recoverable_codes"]
    _utf8(key, "cache_key")
    if type(initial) is not dict:
        raise ValueError("initial_cache must map strings to strings")
    cache = {}
    for k, v in initial.items():
        _utf8(k, "initial_cache key")
        cache[k] = _utf8(v, "initial_cache value")
    if type(outputs) is not list or any(type(v) is not str or not v for v in outputs):
        raise ValueError("compile_outputs must be an array of nonempty strings")
    if type(codes) is not list or any(type(code) is not int for code in codes):
        raise ValueError("recoverable_codes must be an array of integers")
    if type(script) is not list or not script:
        raise ValueError("loader_script must be a nonempty array")
    for i, action in enumerate(script):
        if action != "OK":
            _check_fields(action, {"error_code"}, f"loader_script[{i}]")
            if type(action["error_code"]) is not int:
                raise ValueError(f"loader_script[{i}].error_code must be an integer")

    cache_hit_initial = key in cache
    compile_calls = 0
    received = []

    def compile_fn():
        nonlocal compile_calls
        if compile_calls >= len(outputs):
            raise ValueError("compile_outputs exhausted")
        image = _utf8(outputs[compile_calls], f"compile_outputs[{compile_calls}]")
        compile_calls += 1
        return image

    def loader_fn(image):
        i = len(received)
        if i >= len(script):
            raise ValueError("loader_script exhausted")
        received.append(image.decode("utf-8"))
        action = script[i]
        if action != "OK":
            raise ModuleLoadError(action["error_code"])
        return "OK"

    try:
        result = load_module_with_retry(
            cache, key, compile_fn, loader_fn, recoverable_codes=frozenset(codes)
        )
    except ModuleLoadError as exc:
        ok, error_code = False, exc.code
    else:
        ok, error_code = result["ok"], None

    if compile_calls != len(outputs) or len(received) != len(script):
        raise ValueError("unused entries in compile_outputs or loader_script")
    return {"expected": {
        "ok": ok,
        "error_code": error_code,
        "attempts_loader_calls": len(received),
        "compile_calls": compile_calls,
        "cache_hit_initial": cache_hit_initial,
        "cache_final": {k: v.decode("utf-8") for k, v in cache.items()},
        "loader_received_inputs": received,
    }}


def build_retry_trace_scenarios() -> dict:
    """Exercise both initial cache paths and all scripted first/second outcomes."""
    scenarios = []

    def add(name, initial, outputs, script, codes):
        case = {
            "name": name,
            "initial_cache": initial,
            "cache_key": "module",
            "compile_outputs": outputs,
            "loader_script": script,
            "recoverable_codes": codes,
        }
        case.update(_replay_retry(case))
        scenarios.append(case)

    def error(code):
        return {"error_code": code}

    add("hit_ok", {"module": "v1"}, [], ["OK"], [7])
    add("miss_ok", {}, ["v1"], ["OK"], [7])
    add("hit_retry_ok", {"module": "v1", "other": "keep"}, ["v2"], [error(7), "OK"], [7])
    add("hit_fatal", {"module": "v1"}, [], [error(-7)], [7])
    add("hit_retry_recoverable", {"module": "v1"}, ["v2"], [error(7), error(7)], [7])
    add("hit_retry_fatal", {"module": "v1"}, ["v2"], [error(7), error(9)], [7])
    add("miss_retry_ok", {}, ["v1", "v2"], [error(-7), "OK"], [7, -7])
    add("miss_fatal", {"other": "keep"}, ["v1"], [error(7)], [])
    add("miss_retry_recoverable", {}, ["v1", "v2"], [error(7), error(-7)], [7, -7])
    add("miss_retry_fatal", {}, ["v1", "v2"], [error(7), error(9)], [7])
    return {"schema_version": RETRY_TRACE_SCHEMA, "scenarios": scenarios}


def _compare(actual, reference, path):
    """Check wire types recursively so e.g. True cannot stand in for 1."""
    if type(actual) is not type(reference):
        raise ValueError(f"{path} must have type {type(reference).__name__}")
    if type(reference) is dict:
        _check_fields(actual, reference.keys(), path)
        for key, value in reference.items():
            _compare(actual[key], value, f"{path}.{key}")
    elif type(reference) is list:
        if len(actual) != len(reference):
            raise ValueError(f"{path} must have length {len(reference)}")
        for i, value in enumerate(reference):
            _compare(actual[i], value, f"{path}[{i}]")
    elif actual != reference:
        raise ValueError(f"{path} differs from the model")


def validate_cache_traces(doc_lru: dict, doc_retry: dict) -> list[str]:
    """Return structural and replay errors, reporting the first mismatch per case."""
    errors = []

    def validate(doc, label, version, fields, replay):
        try:
            _check_fields(doc, {"schema_version", "scenarios"}, label)
            _compare(doc["schema_version"], version, f"{label}.schema_version")
            cases = doc["scenarios"]
            if type(cases) is not list or not cases:
                raise ValueError(f"{label}.scenarios must be a nonempty array")
        except ValueError as exc:
            errors.append(str(exc))
            return

        names = set()
        for i, case in enumerate(cases):
            path = f"{label}.scenarios[{i}]"
            try:
                _check_fields(case, fields, "scenario")
                name = case["name"]
                _utf8(name, "name")
                if not name or name in names:
                    raise ValueError("name must be a unique nonempty string")
                names.add(name)
                for key, value in replay(case).items():
                    _compare(case[key], value, key)
            except ValueError as exc:
                errors.append(f"{path} {exc}")

    validate(doc_lru, "lru", LRU_TRACE_SCHEMA, {
        "name", "capacity", "evict_count", "ops", "expected_states", "final_stats",
    }, _replay_lru)
    validate(doc_retry, "retry", RETRY_TRACE_SCHEMA, {
        "name", "initial_cache", "cache_key", "compile_outputs", "loader_script",
        "recoverable_codes", "expected",
    }, _replay_retry)
    return errors
