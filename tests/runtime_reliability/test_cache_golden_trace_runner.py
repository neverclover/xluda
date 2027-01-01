"""CPU-only integration tests for the two-line native cache harness protocol."""

import json
import subprocess
import sys
import time
import unittest
from copy import deepcopy
from unittest.mock import patch

from tools.cache_c_golden_vectors import (
    build_lru_trace_scenarios,
    build_retry_trace_scenarios,
)
from tools.cache_golden_trace_runner import (
    CACHE_HARNESS_PROTOCOL,
    build_lru_harness_request,
    build_retry_harness_request,
    compare_lru_harness_response,
    compare_retry_harness_response,
    run_cache_harness_subprocess,
    validate_cache_harness_responses,
)


# Keep the child independent of the vector generator and the runner. Its only
# inputs are the two request lines and the fault selected on the command line.
_HARNESS = r"""
import json
import sys
from tools.cache_fingerprint_retry_model import (
    BoundedLruCache, ModuleLoadError, load_module_with_retry,
)

fault = sys.argv[1]

def read_request(kind, fields):
    line = sys.stdin.buffer.readline()
    assert line.endswith(b"\n")
    request = json.loads(line.decode("utf-8"))
    assert request.keys() == {"kind", "protocol_version", "scenarios"}
    assert request["kind"] == kind
    assert type(request["protocol_version"]) is int and request["protocol_version"] == 1
    assert request["scenarios"]
    for case in request["scenarios"]:
        assert case.keys() == fields
    return request["scenarios"]

def evict_before_overwrite(cache):
    # Simulate checking capacity before checking membership. Rebuild survivors
    # using public operations and undo the bookkeeping of those extra calls.
    keep = cache.keys_mru_to_lru()[:-cache.evict_count]
    pairs = [(k, cache.get(k)) for k in reversed(keep)]
    cache.clear()
    for k, v in pairs:
        cache.put(k, v)
    cache.hits -= len(keep)
    cache.puts -= len(keep)
    cache.evictions_events += 1
    cache.evicted_entries += cache.evict_count

def run_lru(case):
    cache = BoundedLruCache(case["capacity"], case["evict_count"])
    states = []
    for step in case["ops"]:
        op, key = step["op"], step["key"]
        value = None
        if op == "put":
            if fault == "overwrite" and len(cache) == cache.capacity and cache.contains(key):
                evict_before_overwrite(cache)
            cache.put(key, step["value"])
        elif op == "get":
            value = cache.get(key)
        elif op == "contains":
            value = cache.contains(key)
            if fault == "promote" and value:
                cache.get(key)
                cache.hits -= 1
        elif op == "clear":
            cache.clear()
        else:
            raise AssertionError(op)
        states.append({"return_value": value, "mru_to_lru": cache.keys_mru_to_lru(),
                       "stats": cache.stats()})
    return {"name": case["name"], "expected_states": states, "final_stats": cache.stats()}

def run_retry(case):
    key = case["cache_key"]
    cache = {k: v.encode("utf-8") for k, v in case["initial_cache"].items()}
    codes = set(case["recoverable_codes"])
    outputs, script = case["compile_outputs"], case["loader_script"]
    if fault == "fatal" and script[0] != "OK" and script[0]["error_code"] not in codes:
        # Make a real extra compilation and load possible on the invalid path.
        codes.add(script[0]["error_code"])
        outputs.append("replacement")
        script.append("OK")
    compiled, received = [], []

    def compile_image():
        image = outputs[len(compiled)].encode("utf-8")
        compiled.append(image)
        return image

    def load_image(image):
        action = script[len(received)]
        received.append(image)
        if action != "OK":
            raise ModuleLoadError(action["error_code"])
        return "loaded"

    def dispatch(image):
        if fault == "stale" and received:
            image = received[0]
        return load_image(image)

    hit = key in cache
    try:
        outcome = load_module_with_retry(cache, key, compile_image, dispatch,
                                         recoverable_codes=codes)
    except ModuleLoadError as exc:
        ok, code = False, exc.code
    else:
        ok, code = outcome["ok"], None
    assert len(outputs) == len(compiled) and len(script) == len(received)
    return {"name": case["name"], "actual": {
        "ok": ok, "error_code": code, "attempts_loader_calls": len(received),
        "compile_calls": len(compiled), "cache_hit_initial": hit,
        "cache_final": {k: v.decode("utf-8") for k, v in cache.items()},
        "loader_received_inputs": [v.decode("utf-8") for v in received],
    }}

lru = read_request("lru", {"name", "capacity", "evict_count", "ops"})
retry = read_request("retry", {"name", "cache_key", "initial_cache", "compile_outputs",
                               "loader_script", "recoverable_codes"})
assert sys.stdin.buffer.read() == b""
left = {"protocol_version": 1, "results": [run_lru(case) for case in lru]}
right = {"protocol_version": 1, "results": [run_retry(case) for case in retry]}

if fault == "protocol":
    left["protocol_version"], right["protocol_version"] = True, 1.0
elif fault == "types":
    state = left["results"][4]["expected_states"][2]
    state["return_value"] = 1
    state["stats"]["misses"] = False
    left["results"][4]["final_stats"]["hits"] = 0.0
    right["results"][0]["actual"].update(ok=1, compile_calls=False, cache_hit_initial=1)
elif fault == "bool_and_one":
    left["results"][4]["expected_states"][2]["return_value"] = 1
    left["results"][6]["expected_states"][256]["stats"]["evictions_events"] = True
elif fault == "reverse_inputs":
    for result in right["results"]:
        result["actual"]["loader_received_inputs"].reverse()
elif fault == "stall_after_lru":
    left["results"][0]["expected_states"][0]["stats"]["puts"] = 0
elif fault == "order":
    for response in (left, right):
        results = response["results"]
        results[0], results[1] = results[1], results[0]
elif fault == "missing":
    for response in (left, right):
        response["results"].pop()
elif fault == "extra":
    left["results"].append({"name": "surprise"})
    right["results"].append(right["results"][0])
elif fault == "many":
    for result in right["results"][:2]:
        result["actual"].update({f"extra{i}": i for i in range(35)})
elif fault == "repeated":
    first = right["results"][0]
    first["actual"].clear()
    right["results"].extend([first] * 34)

def encode(response):
    return json.dumps(response, ensure_ascii=False).encode("utf-8") + b"\n"

out = sys.stdout.buffer
out.write(b"{\n" if fault == "bad_json" else encode(left))
if fault in ("abort_after_lru", "stall_after_lru"):
    out.flush()
    sys.stderr.buffer.write(b"LRU sent\n")
    sys.stderr.buffer.flush()
    if fault == "abort_after_lru":
        import os
        os._exit(17)
    import time
    time.sleep(30)
if fault != "one_line":
    out.write(b"\xff\n" if fault == "bad_utf8" else encode(right))
if fault == "noise":
    out.write(b"debug\n")
if fault == "exit":
    sys.stderr.buffer.write(b"x" * 70000 + b"failure")
    sys.exit(23)
"""


def _command(fault):
    return [sys.executable, "-B", "-c", _HARNESS, fault]


class RequestTests(unittest.TestCase):
    def test_lru_inputs_are_detached(self):
        doc = build_lru_trace_scenarios(random_count=0)
        request = build_lru_harness_request(doc)
        self.assertEqual(CACHE_HARNESS_PROTOCOL, 1)
        self.assertEqual(request["kind"], "lru")
        self.assertEqual(request["protocol_version"], 1)
        for sent, case in zip(request["scenarios"], doc["scenarios"], strict=True):
            self.assertEqual(sent, {k: case[k] for k in ("name", "capacity", "evict_count", "ops")})
        request["scenarios"][0]["ops"][0]["key"] = "changed"
        self.assertEqual(doc["scenarios"][0]["ops"][0]["key"], "a")

    def test_retry_inputs_are_detached(self):
        doc = build_retry_trace_scenarios()
        request = build_retry_harness_request(doc)
        self.assertEqual(request["kind"], "retry")
        for sent, case in zip(request["scenarios"], doc["scenarios"], strict=True):
            self.assertEqual(sent, {k: v for k, v in case.items() if k != "expected"})
        request["scenarios"][2]["loader_script"][0]["error_code"] = 9
        self.assertEqual(doc["scenarios"][2]["loader_script"][0]["error_code"], 7)

    def test_invalid_envelopes(self):
        for builder in (build_lru_harness_request, build_retry_harness_request):
            for doc in (None, [], {}, {"schema_version": 1, "scenarios": []}):
                with self.subTest(builder=builder.__name__, doc=doc), self.assertRaises(ValueError):
                    builder(doc)

    def test_lru_invalid_inputs_and_inconsistent_snapshots(self):
        doc = build_lru_trace_scenarios(random_count=0)
        doc["scenarios"] = doc["scenarios"][:1]
        for field, value in (("capacity", True), ("evict_count", 2), ("ops", []),
                             ("ops", [{"op": "get", "key": 1}]), ("final_stats", {})):
            bad = deepcopy(doc)
            bad["scenarios"][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                build_lru_harness_request(bad)
        doc["schema_version"] = True
        with self.assertRaisesRegex(ValueError, "schema_version"):
            build_lru_harness_request(doc)

    def test_retry_invalid_inputs_and_inconsistent_outcome(self):
        for field, value in (("name", "miss_ok"), ("compile_outputs", ["unused"]),
                             ("loader_script", [{"error_code": True}]), ("initial_cache", []),
                             ("recoverable_codes", [False]), ("expected", {})):
            doc = build_retry_trace_scenarios()
            doc["scenarios"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                build_retry_harness_request(doc)


class HarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lru = build_lru_trace_scenarios()
        cls.retry = build_retry_trace_scenarios()

    def replay(self, fault):
        report = run_cache_harness_subprocess(_command(fault), self.lru, self.retry)
        self.assertEqual(report["returncode"], 0, report["stderr_tail"])
        self.assertEqual(report["stderr_tail"], "")
        if fault != "none":
            self.assertFalse(report["ok"])
        return report["lru_errors"], report["retry_errors"]

    def test_default_traces_in_full(self):
        self.assertEqual(len(self.lru["scenarios"]), 17)
        self.assertEqual(len(self.retry["scenarios"]), 10)
        report = run_cache_harness_subprocess(_command("none"), self.lru, self.retry)
        self.assertEqual(report, {"ok": True, "lru_errors": [], "retry_errors": [],
                                  "returncode": 0, "stderr_tail": ""})

    def test_unicode_and_newlines_round_trip(self):
        lru = build_lru_trace_scenarios(random_count=0)
        lru["scenarios"][0]["name"] = "容量\n一"
        retry = build_retry_trace_scenarios()
        case = retry["scenarios"][0]
        case["initial_cache"]["module"] = "镜像\r\n一"
        case["expected"]["cache_final"]["module"] = "镜像\r\n一"
        case["expected"]["loader_received_inputs"] = ["镜像\r\n一"]
        report = run_cache_harness_subprocess(_command("none"), lru, retry)
        self.assertTrue(report["ok"], report)

    def test_contains_must_not_promote(self):
        lru, retry = self.replay("promote")
        self.assertEqual(retry, [])
        self.assertRegex(lru[0], r"contains_observes.*step\[2\].*mru_to_lru\[0\]")

    def test_overwrite_at_capacity_must_not_evict(self):
        lru, retry = self.replay("overwrite")
        self.assertEqual(retry, [])
        self.assertRegex(lru[0], r"overwrite_at_capacity.*step\[2\].*stats.evictions_events")
        self.assertRegex("\n".join(lru), r"overwrite_at_capacity.*final_stats.evicted_entries")

    def test_fatal_code_must_not_retry_on_hit_or_miss(self):
        lru, retry = self.replay("fatal")
        self.assertEqual(lru, [])
        for name in ("hit_fatal", "miss_fatal"):
            self.assertRegex("\n".join(retry), name + r".*attempts_loader_calls")
            self.assertRegex("\n".join(retry), name + r".*compile_calls")

    def test_second_load_must_use_recompiled_image(self):
        lru, retry = self.replay("stale")
        self.assertEqual(lru, [])
        self.assertEqual(len(retry), 6)
        for error in retry:
            self.assertIn("loader_received_inputs[1]", error)
        for name in ("hit_retry_ok", "miss_retry_ok"):
            self.assertRegex("\n".join(retry), name + r".*loader_received_inputs\[1\]")

    def test_equal_numbers_of_different_types_fail_individually(self):
        lru, retry = self.replay("types")
        self.assertEqual(len(lru), 3)
        self.assertEqual(len(retry), 3)
        for field in ("return_value", "stats.misses", "final_stats.hits"):
            self.assertIn(field, "\n".join(lru))
        for field in ("ok", "compile_calls", "cache_hit_initial"):
            self.assertIn("actual." + field, "\n".join(retry))

    def test_protocol_version_requires_an_integer(self):
        for errors in self.replay("protocol"):
            self.assertEqual(len(errors), 1)
            self.assertIn("protocol_version", errors[0])

    def test_order_is_significant(self):
        lru, retry = self.replay("order")
        for errors, name in ((lru, "capacity_one"), (retry, "hit_ok")):
            self.assertEqual(len(errors), 2)
            self.assertRegex("\n".join(errors), name + ".*out of order")

    def test_missing_scenarios(self):
        lru, retry = self.replay("missing")
        self.assertRegex(lru[0], "missing.*random_09")
        self.assertRegex(retry[0], "missing.*miss_retry_fatal")

    def test_extra_and_duplicate_scenarios(self):
        lru, retry = self.replay("extra")
        self.assertRegex(lru[0], "unexpected.*surprise")
        self.assertRegex(retry[0], "duplicate.*hit_ok")

    def test_retry_limit_restarts_per_scenario(self):
        lru, retry = self.replay("many")
        self.assertEqual(lru, [])
        self.assertEqual(len(retry), 40)
        for name in ("hit_ok", "miss_ok"):
            errors = [e for e in retry if name in e]
            self.assertEqual(len(errors), 20)
            self.assertIn("extra19", errors[-1])

    def test_duplicate_results_share_the_retry_limit(self):
        lru, retry = self.replay("repeated")
        self.assertEqual(lru, [])
        self.assertEqual(len(retry), 20)
        self.assertTrue(all("hit_ok" in error for error in retry))
        self.assertEqual(sum("missing" in error for error in retry), 7)
        self.assertEqual(sum("duplicate" in error for error in retry), 13)

    def computed_responses(self, lru):
        requests = (build_lru_harness_request(lru), build_retry_harness_request(self.retry))
        data = "".join(json.dumps(obj) + "\n" for obj in requests).encode("utf-8")
        child = subprocess.run(_command("none"), input=data, capture_output=True,
                               check=True, timeout=30)
        return tuple(map(json.loads, child.stdout.splitlines()))

    def test_combined_validation_checks_exact_fields_and_lengths(self):
        left, right = self.computed_responses(self.lru)
        self.assertEqual(validate_cache_harness_responses(left, right, self.lru, self.retry),
                         {"ok": True, "lru_errors": [], "retry_errors": []})
        states = left["results"][0]["expected_states"]
        states[1]["stats"].pop("size")
        states[1]["stats"]["unknown"] = 1
        states.pop()
        actual = right["results"][0]["actual"]
        actual.pop("error_code")
        actual["cache_final"]["module"] = 1
        actual["loader_received_inputs"].append("extra")
        report = validate_cache_harness_responses(left, right, self.lru, self.retry)
        self.assertFalse(report["ok"])
        self.assertEqual(report["lru_errors"], compare_lru_harness_response(left, self.lru))
        self.assertEqual(report["retry_errors"], compare_retry_harness_response(right, self.retry))
        self.assertEqual(len(report["lru_errors"]), 3)
        self.assertEqual(len(report["retry_errors"]), 3)
        self.assertRegex(report["lru_errors"][-1], r"capacity_one.*step\[4\]")
        for field in ("error_code", "cache_final.module", "loader_received_inputs"):
            self.assertIn(field, "\n".join(report["retry_errors"]))

    def test_malformed_first_line_preserves_retry_result(self):
        lru, retry = self.replay("bad_json")
        self.assertIn("invalid JSON", lru[0])
        self.assertEqual(retry, [])

    def test_invalid_utf8_preserves_lru_result(self):
        lru, retry = self.replay("bad_utf8")
        self.assertEqual(lru, [])
        self.assertIn("invalid JSON", retry[0])

    def test_missing_second_line(self):
        lru, retry = self.replay("one_line")
        self.assertEqual(lru, [])
        self.assertIn("missing", retry[0])

    def test_extra_stdout_line_is_rejected(self):
        for errors in self.replay("noise"):
            self.assertIn("stdout", errors[0])

    def test_nonzero_exit_fails_even_with_correct_responses(self):
        report = run_cache_harness_subprocess(_command("exit"), self.lru, self.retry)
        self.assertFalse(report["ok"])
        self.assertEqual(report["returncode"], 23)
        self.assertEqual(report["stderr_tail"], "x" * (4096 - 7) + "failure")
        self.assertIn("23", report["lru_errors"][0])
        self.assertIn("23", report["retry_errors"][0])

    def test_timeout_while_child_ignores_stdin(self):
        argv = [sys.executable, "-B", "-c", "import time; time.sleep(30)"]
        start = time.monotonic()
        report = run_cache_harness_subprocess(argv, self.lru, self.retry, timeout_s=0.5)
        self.assertLess(time.monotonic() - start, 10)
        self.assertFalse(report["ok"])
        self.assertIsNone(report["returncode"])
        self.assertIn("timeout", report["lru_errors"][0])
        self.assertIn("timeout", report["retry_errors"][0])

    def run_partial_response(self, fault, timeout_s):
        # Keep a reference to the real child. Calling poll() or wait() here
        # could hide a failure to reap it in the runner.
        launch = subprocess.Popen
        children = []

        def track_child(*args, **kwargs):
            child = launch(*args, **kwargs)
            children.append(child)
            return child

        with patch.object(subprocess, "Popen", track_child):
            report = run_cache_harness_subprocess(
                _command(fault), self.lru, self.retry, timeout_s=timeout_s
            )
        self.assertEqual(len(children), 1)
        child = children[0]
        self.assertIsNotNone(child.returncode)
        for pipe in (child.stdin, child.stdout, child.stderr):
            self.assertTrue(pipe.closed)
        self.assertIs(report["ok"], False)
        self.assertEqual(report["stderr_tail"], "LRU sent\n")
        return report

    def test_abrupt_exit_after_first_response_reports_both_failures_and_reaps(self):
        report = self.run_partial_response("abort_after_lru", timeout_s=30)
        self.assertEqual(report["returncode"], 17)
        self.assertEqual(len(report["lru_errors"]), 1)
        self.assertIn("returncode 17", report["lru_errors"][0])
        self.assertCountEqual(report["retry_errors"], [
            "retry missing response line", "harness exited with returncode 17",
        ])

    def test_timeout_preserves_first_response_differences_and_reaps(self):
        report = self.run_partial_response("stall_after_lru", timeout_s=3)
        self.assertIsNone(report["returncode"])
        self.assertIn("timeout", report["lru_errors"][0])
        self.assertIn("timeout", report["retry_errors"][0])
        self.assertRegex("\n".join(report["lru_errors"]),
                         r"capacity_one.*step\[0\].*stats\.puts expected 1, got 0")
        self.assertIn("retry missing response line", report["retry_errors"])

    def test_json_true_and_one_are_distinct_in_both_directions(self):
        lru, retry = self.replay("bool_and_one")
        self.assertEqual(retry, [])
        self.assertEqual(len(lru), 2)
        self.assertRegex(lru[0], r"contains_observes.*step\[2\].*return_value expected bool, got int")
        self.assertRegex(lru[1], r"scan_300.*step\[256\].*stats\.evictions_events expected int, got bool")

    def test_reversed_loader_inputs_identify_both_indices_for_every_retry(self):
        lru, retry = self.replay("reverse_inputs")
        self.assertEqual(lru, [])
        self.assertEqual(len(retry), 12)
        for offset, name in enumerate((
            "hit_retry_ok", "hit_retry_recoverable", "hit_retry_fatal",
            "miss_retry_ok", "miss_retry_recoverable", "miss_retry_fatal",
        )):
            with self.subTest(scenario=name):
                first, second = retry[2 * offset:2 * offset + 2]
                self.assertIn(f"'{name}'.actual.loader_received_inputs[0] expected 'v1', got 'v2'",
                              first)
                self.assertIn(f"'{name}'.actual.loader_received_inputs[1] expected 'v2', got 'v1'",
                              second)

    def test_combined_validation_collects_early_and_late_errors_under_load(self):
        lru = build_lru_trace_scenarios(seed=999, random_count=30, random_steps=200)
        left, right = self.computed_responses(lru)
        self.assertEqual(sum(len(r["expected_states"]) for r in left["results"]), 6340)
        self.assertTrue(validate_cache_harness_responses(left, right, lru, self.retry)["ok"])
        left["results"][0]["expected_states"][0]["stats"]["puts"] = 0
        left["results"][6]["expected_states"][256]["mru_to_lru"][0] = "k255"
        last = left["results"][-1]
        last["expected_states"][-1]["stats"]["size"] = -1
        last["final_stats"]["evicted_entries"] = -1
        right["results"][0]["actual"]["cache_hit_initial"] = False
        right["results"][2]["actual"]["cache_final"]["other"] = "lost"
        right["results"][-1]["actual"].update(error_code=7, attempts_loader_calls=3)

        report = validate_cache_harness_responses(left, right, lru, self.retry)
        self.assertIs(report["ok"], False)
        self.assertEqual(len(report["lru_errors"]), 4)
        self.assertEqual(len(report["retry_errors"]), 4)
        for pattern in (r"capacity_one.*step\[0\].*stats\.puts",
                        r"scan_300.*step\[256\].*mru_to_lru\[0\]",
                        r"random_29.*step\[199\].*stats\.size",
                        r"random_29.*final_stats\.evicted_entries"):
            self.assertRegex("\n".join(report["lru_errors"]), pattern)
        for pattern in (r"hit_ok.*actual\.cache_hit_initial",
                        r"hit_retry_ok.*actual\.cache_final\.other",
                        r"miss_retry_fatal.*actual\.error_code",
                        r"miss_retry_fatal.*actual\.attempts_loader_calls"):
            self.assertRegex("\n".join(report["retry_errors"]), pattern)


if __name__ == "__main__":
    unittest.main()
