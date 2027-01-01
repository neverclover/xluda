"""CPU-only protocol and real pipe tests for the trap golden trace runner."""

from copy import deepcopy
import json
import subprocess
import sys
import unittest
from unittest.mock import patch

from tools import trap_golden_trace_runner as runner
from tools.trap_c_golden_vectors import C_OP_MAP, _replay, build_golden_scenarios


def hand_cases():
    return build_golden_scenarios(num_random_scenarios=0)["scenarios"]


def golden_response(case):
    return {
        "protocol_version": 1,
        "returns": list(case["expected_returns"]),
        "snapshots": deepcopy(case["expected_snapshots_after_each_step"]),
    }


class RequestTests(unittest.TestCase):
    def test_exact_request_including_void_operations(self):
        case = hand_cases()[3]
        before = deepcopy(case)
        request = runner.build_trace_request(case)
        self.assertIs(type(runner.PROTOCOL_VERSION), int)
        self.assertEqual(runner.PROTOCOL_VERSION, 1)
        self.assertEqual(request, {
            "protocol_version": 1,
            "scenario_name": "hand_reset_twice",
            "sticky_policy": "context_sticky",
            "trap_return_code": 710,
            "initial_threads": 4,
            "ops": [
                {"op": "trap", "thread_id": 1, "code": 13},
                {"op": "set_last_error", "thread_id": 2, "code": -9},
                {"op": "sync", "thread_id": 0},
                {"op": "reset_context", "thread_id": 2},
                {"op": "reset_context", "thread_id": 3},
                {"op": "sync", "thread_id": 1},
                {"op": "get_last_error", "thread_id": 2},
                {"op": "peek_last_error", "thread_id": 1},
            ],
        })
        request["ops"][0]["code"] = 99
        self.assertEqual(case, before)

    def test_only_input_fields_cross_the_wire(self):
        case = hand_cases()[5]
        for step in case["steps"]:
            step["annotation"] = "local"
            step.setdefault("code", 99)
        ops = runner.build_trace_request(case)["ops"]
        self.assertEqual(ops[4]["code"], 0)
        for op in ops:
            keys = {"op", "thread_id"}
            if op["op"] in ("trap", "set_last_error"):
                keys.add("code")
            self.assertEqual(op.keys(), keys)

    def test_missing_fields_and_non_list_steps(self):
        case = hand_cases()[0]
        for key in ("name", "sticky_policy", "trap_return_code", "initial_threads", "steps"):
            invalid = case.copy()
            del invalid[key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                runner.build_trace_request(invalid)
        for invalid in (None, [], "case", dict(case, steps=()), dict(case, steps=None)):
            with self.subTest(value=type(invalid)), self.assertRaises(ValueError):
                runner.build_trace_request(invalid)

    def test_malformed_steps_are_value_errors(self):
        case = hand_cases()[0]
        for step in (None, {}, {"op": [], "thread_id": 0}, {"op": "sync"},
                     {"op": "trap", "thread_id": 1}, {"op": "set_last_error", "thread_id": 2},
                     {"op": "sync", "thread_id": False}, {"op": "unknown", "thread_id": 0},
                     {"op": "trap", "thread_id": 0, "code": True}):
            with self.subTest(step=step), self.assertRaises(ValueError):
                runner.build_trace_request(dict(case, steps=[step]))


class ResponseTests(unittest.TestCase):
    def setUp(self):
        self.case = hand_cases()[3]
        self.response = golden_response(self.case)

    def test_valid_responses_all_default_scenarios(self):
        for case in build_golden_scenarios()["scenarios"]:
            with self.subTest(name=case["name"]):
                response = golden_response(case)
                self.assertEqual(runner.validate_trace_response(response, case), [])
                self.assertEqual(runner.compare_trace_to_expected(response, case), [])

    def test_malformed_envelopes_return_errors(self):
        for bad in (None, [], 1, True, "invalid", {}, {"protocol_version": 1}):
            with self.subTest(bad=bad):
                errors = runner.validate_trace_response(bad, self.case)
                self.assertTrue(errors)
                self.assertTrue(all(isinstance(error, str) for error in errors))
                self.assertEqual(runner.compare_trace_to_expected(bad, self.case), errors)
        for version in (True, 1.0, "1", 0, 2, None):
            with self.subTest(version=version):
                bad = dict(self.response, protocol_version=version)
                self.assertIn("protocol_version", runner.validate_trace_response(bad, self.case)[0])

    def test_lists_and_lengths_are_mandatory(self):
        for key in ("returns", "snapshots"):
            values = self.response[key]
            for bad in (None, {}, tuple(values), values[1:], values + values[:1]):
                with self.subTest(key=key, kind=type(bad)):
                    response = {**self.response, key: bad}
                    self.assertIn(key, runner.validate_trace_response(response, self.case)[0])

    def test_exact_return_types_for_all_six_operations(self):
        invalid = {
            "trap": (1, 0, None),
            "set_last_error": (False, 0, ""),
            "reset_context": (True, 1, []),
            "sync": (False, 0.0, None),
            "get_last_error": (False, 0.0, "0"),
            "peek_last_error": (False, 0.0, None),
        }
        self.assertEqual(invalid.keys(), C_OP_MAP.keys())
        for i, step in enumerate(self.case["steps"]):
            op = step["op"]
            for wrong in invalid[op]:
                with self.subTest(op=op, value=wrong):
                    response = golden_response(self.case)
                    response["returns"][i] = wrong
                    errors = runner.validate_trace_response(response, self.case)
                    self.assertEqual(len(errors), 1)
                    self.assertIn(f"returns[{i}]", errors[0])
                    self.assertIn(op, errors[0])

    def test_snapshot_shape_and_scalar_types(self):
        original = self.response["snapshots"][0]
        missing = original.copy()
        del missing["trap_flag"]
        for bad in (None, [], missing, dict(original, extra=4), dict(original, context_id=3),
                    dict(original, sticky_policy=False), dict(original, trap_return_code=710.0),
                    dict(original, trap_event_count=True), dict(original, context_reset_count=False),
                    dict(original, sync_calls_count=0.0), dict(original, trap_flag="13")):
            with self.subTest(state=bad):
                self.response["snapshots"][0] = bad
                errors = runner.validate_trace_response(self.response, self.case)
                self.assertIn("snapshots[0]", errors[0])

    def test_thread_slot_normalization(self):
        state = self.response["snapshots"][0]
        for slots in (None, {}, [None], [[1]], [[1, 2, 3]], [(1, 710)], [["1", 710]],
                      [[True, 710]], [[1, False]], [[1, 2.0]], [[0, 0]], [[0, 2], [0, 3]],
                      [[10, 5], [2, -9]]):
            with self.subTest(slots=slots):
                state["thread_last_errors"] = slots
                errors = runner.validate_trace_response(self.response, self.case)
                self.assertIn("thread_last_errors", errors[0])
        state["thread_last_errors"] = [[-2, -5], [0, 3], [10, 4]]
        self.assertEqual(runner.validate_trace_response(self.response, self.case), [])
        self.assertIn("thread_last_errors", runner.compare_trace_to_expected(self.response, self.case)[0])

    def test_compare_reports_each_difference_with_step_and_values(self):
        self.response["returns"][0] = False
        self.response["returns"][2] = -1
        self.response["snapshots"][2]["trap_flag"] = 0
        self.response["snapshots"][3]["context_reset_count"] = 2
        self.assertEqual(runner.validate_trace_response(self.response, self.case), [])
        self.assertEqual(runner.compare_trace_to_expected(self.response, self.case), [
            "returns[0] (trap) expected True, got False",
            "returns[2] (sync) expected 710, got -1",
            "snapshots[2].trap_flag (sync) expected 13, got 0",
            "snapshots[3].context_reset_count (reset_context) expected 1, got 2",
        ])

    def test_bad_golden_shapes_do_not_raise(self):
        for case in (None, {}, dict(self.case, steps=None), dict(self.case, steps=[{}] * 8),
                     dict(self.case, expected_returns=[]),
                     dict(self.case, expected_snapshots_after_each_step=[None] * 8)):
            with self.subTest(kind=type(case)):
                self.assertTrue(runner.compare_trace_to_expected(self.response, case))

    def test_compare_rejects_equal_valued_bool_and_int_returns(self):
        case = dict(self.case, trap_return_code=1)
        case.update(_replay(case))
        response = golden_response(case)
        self.assertIs(response["returns"][0], True)
        self.assertIs(type(response["returns"][2]), int)
        self.assertEqual(response["returns"][2], 1)
        response["returns"][0] = 1
        response["returns"][2] = True
        response["returns"][5] = False
        self.assertEqual(runner.compare_trace_to_expected(response, case), [
            "returns[0] (trap) expected bool, got int",
            "returns[2] (sync) expected int, got bool",
            "returns[5] (sync) expected int, got bool",
        ])

    def test_compare_checks_nested_slot_types_on_both_sides(self):
        expected = self.case["expected_snapshots_after_each_step"][0]
        actual = self.response["snapshots"][0]
        for side, state in (("response", actual), ("golden", expected)):
            with self.subTest(side=side):
                state["thread_last_errors"][0][0] = True
                errors = runner.compare_trace_to_expected(self.response, self.case)
                self.assertEqual(len(errors), 1)
                self.assertIn("snapshots[0]", errors[0])
                self.assertIn("thread_last_errors", errors[0])
                state["thread_last_errors"][0][0] = 1


class JsonLinesTests(unittest.TestCase):
    def test_compact_utf8_and_line_boundaries(self):
        records = [{"name": "多线程\u2028回放\n"}, {"ops": [], "value": None}]
        raw = runner.encode_requests_jsonl(records)
        self.assertEqual(raw, '{"name":"多线程\u2028回放\\n"}\n{"ops":[],"value":null}\n'.encode())
        self.assertEqual(runner.decode_responses_jsonl(raw, 2), records)
        self.assertEqual(runner.encode_requests_jsonl([]), b"")

    def test_blank_lines_crlf_and_no_final_newline(self):
        raw = b'\n \t\r\n{"n":1}\r\n\n{"n":2}'
        self.assertEqual(runner.decode_responses_jsonl(raw, 2), [{"n": 1}, {"n": 2}])
        self.assertEqual(runner.decode_responses_jsonl(b" \n\n", 0), [])

    def test_missing_and_extra_lines(self):
        for count in (0, 2):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "line count"):
                runner.decode_responses_jsonl(b"{}\n", count)

    def test_invalid_data_has_short_line_diagnostics(self):
        for raw in (b'{"v":"\xff"}', b"[" * 5000, b"x" * 10000, b"null", b"[]", b'{"v":NaN}'):
            with self.subTest(size=len(raw)), self.assertRaises(ValueError) as caught:
                runner.decode_responses_jsonl(b"\n" + raw, 1)
            self.assertIn("line 2", str(caught.exception))
            self.assertLess(len(str(caught.exception)), 100)

    def test_unicode_scenario_names_preserve_newline_and_literal_escape(self):
        case = hand_cases()[0]
        names = ["场景 α\n第二行 🚦", "场景 α\\n第二行 🚦"]
        requests = [runner.build_trace_request(dict(case, name=name)) for name in names]
        raw = runner.encode_requests_jsonl(requests)
        self.assertEqual(raw.count(b"\n"), 2)
        self.assertIn('"scenario_name":"场景 α\\n第二行 🚦"'.encode("utf-8"), raw)
        self.assertIn('"scenario_name":"场景 α\\\\n第二行 🚦"'.encode("utf-8"), raw)
        decoded = runner.decode_responses_jsonl(raw, 2)
        self.assertEqual(decoded, requests)
        self.assertEqual([record["scenario_name"] for record in decoded], names)

    def test_crlf_with_and_without_final_terminator_and_empty_input(self):
        records = [{"text": "a\r\nb"}, {"n": 2}]
        body = b'{"text":"a\\r\\nb"}\r\n \t\r\n{"n":2}'
        for suffix in (b"", b"\r\n", b"\r\n\r\n"):
            with self.subTest(suffix=suffix):
                self.assertEqual(runner.decode_responses_jsonl(body + suffix, 2), records)
        self.assertEqual(runner.decode_responses_jsonl(b"", expected_count=0), [])
        with self.assertRaisesRegex(ValueError, "expected 1, got 0"):
            runner.decode_responses_jsonl(b"", expected_count=1)


# This child receives only the requests. It computes every result independently
# of the golden document and never calls the runner's comparison code.
_REPLAYER = r"""
import json
import sys
import time
from tools.trap_flag_context_model import TrapContextModel

mode = sys.argv[1]
if mode == "sleep":
    time.sleep(20)
    sys.exit(0)
if mode == "exit":
    sys.stdin.buffer.read()
    sys.stderr.buffer.write(("prefix" + "\u96ea" * 1999 + "!").encode("utf-8"))
    sys.exit(3)

for index, line in enumerate(sys.stdin.buffer):
    request = json.loads(line)
    current = TrapContextModel(
        request["scenario_name"],
        sticky_policy=request["sticky_policy"],
        trap_return_code=request["trap_return_code"],
    )
    # Fault injection: reset targets the current context, but the dispatcher
    # and snapshot reader keep using the model cached for the first request.
    if mode != "shared" or index == 0:
        model = current
    returns, snapshots = [], []
    for step in request["ops"]:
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
                result = current.reset_context()
            case _:
                sys.exit(4)
        returns.append(result)
        state = model.snapshot()
        state["thread_last_errors"] = sorted(state["thread_last_errors"].items())
        snapshots.append(state)
    if index == 0:
        if mode == "flag":
            snapshots[0]["trap_flag"] += 1
        if mode == "short":
            returns.pop()
        if mode == "omit":
            continue
    response = {"protocol_version": 1, "returns": returns, "snapshots": snapshots}
    sys.stdout.buffer.write(json.dumps(response, ensure_ascii=False).encode("utf-8") + b"\n")
"""


def child_argv(mode):
    return [sys.executable, "-B", "-c", _REPLAYER, mode]


class SubprocessTests(unittest.TestCase):
    def test_real_replay_default_corpus(self):
        cases = build_golden_scenarios()["scenarios"]
        self.assertEqual(len(cases), 18)
        self.assertEqual(sum(len(case["steps"]) for case in cases), 647)
        report = runner.run_harness_subprocess(child_argv("ok"), cases)
        self.assertEqual(report, {
            "ok": True,
            "total_steps": 647,
            "compared_steps": 647,
            "mismatches": [],
            "scenario_failures": {},
            "returncode": 0,
            "stderr_tail": "",
        })

    def test_one_changed_flag_is_localized(self):
        cases = hand_cases()[:2]
        report = runner.run_harness_subprocess(child_argv("flag"), cases)
        self.assertFalse(report["ok"])
        self.assertEqual(report["compared_steps"], 12)
        error = "snapshots[0].trap_flag (trap) expected 17, got 18"
        self.assertEqual(report["scenario_failures"], {"hand_first_writer": [error]})
        self.assertEqual(report["mismatches"], ["hand_first_writer " + error])

    def test_missing_return_does_not_prevent_next_comparison(self):
        report = runner.run_harness_subprocess(child_argv("short"), hand_cases()[:2])
        self.assertFalse(report["ok"])
        self.assertEqual(report["total_steps"], 12)
        self.assertEqual(report["compared_steps"], 7)
        error = "returns length expected 5, got 4"
        self.assertEqual(report["scenario_failures"], {"hand_first_writer": [error]})
        self.assertEqual(report["mismatches"], ["hand_first_writer " + error])

    def test_missing_line_fails_the_batch(self):
        report = runner.run_harness_subprocess(child_argv("omit"), hand_cases()[:2])
        self.assertFalse(report["ok"])
        self.assertEqual(report["returncode"], 0)
        self.assertEqual(report["compared_steps"], 0)
        self.assertEqual(report["scenario_failures"], {})
        self.assertEqual(report["mismatches"], ["response line count expected 2, got 1"])

    def test_nonzero_exit_preserves_only_last_2000_characters(self):
        secret = "".join(["private", "argument", "marker"])
        report = runner.run_harness_subprocess(child_argv("exit") + [secret], hand_cases())
        out = json.dumps(report)
        self.assertTrue(secret not in out)
        self.assertFalse(report["ok"])
        self.assertEqual(report["returncode"], 3)
        self.assertEqual(report["compared_steps"], 0)
        self.assertEqual(report["mismatches"], ["harness exited with returncode 3"])
        self.assertEqual(report["stderr_tail"], "雪" * 1999 + "!")

    def test_timeout_kills_then_reaps_child_even_with_blocked_stdin(self):
        events = []

        class ObservedProcess(subprocess.Popen):
            def kill(self):
                events.append("kill")
                super().kill()

            def wait(self, *args, **kwargs):
                code = super().wait(*args, **kwargs)
                events.append(("wait", code))
                return code

        secret = "".join(["timeout", "argument", "marker"])
        cases = build_golden_scenarios()["scenarios"]
        with patch.object(subprocess, "Popen", ObservedProcess):
            report = runner.run_harness_subprocess(child_argv("sleep") + [secret], cases, timeout_s=0.5)
        out = json.dumps(report)
        self.assertTrue(secret not in out)
        self.assertFalse(report["ok"])
        self.assertEqual(report["total_steps"], 647)
        self.assertEqual(report["compared_steps"], 0)
        self.assertIn("timeout", report["mismatches"][0])
        self.assertIs(type(report["returncode"]), int)
        self.assertNotEqual(report["returncode"], 0)
        self.assertEqual(events[0], "kill")
        self.assertIn(("wait", report["returncode"]), events[1:])

    def test_launch_failure_omits_executable_and_arguments(self):
        secret = "".join(["missing", "replayer", ".exe"])
        report = runner.run_harness_subprocess([secret], hand_cases()[:1])
        out = json.dumps(report)
        self.assertTrue(secret not in out)
        self.assertFalse(report["ok"])
        self.assertIsNone(report["returncode"])
        self.assertIn("launch", report["mismatches"][0])

    def test_shared_model_leaks_flag_and_slots_only_into_second_scenario(self):
        cases = hand_cases()
        report = runner.run_harness_subprocess(child_argv("shared"), [cases[0], cases[3]])
        self.assertFalse(report["ok"])
        self.assertEqual(report["returncode"], 0)
        self.assertEqual(report["total_steps"], 13)
        self.assertEqual(report["compared_steps"], 13)
        self.assertEqual(report["scenario_failures"].keys(), {"hand_reset_twice"})
        errors = report["scenario_failures"]["hand_reset_twice"]
        self.assertIn("returns[0] (trap) expected True, got False", errors)
        self.assertIn("snapshots[3].trap_flag (reset_context) expected 0, got 17", errors)
        self.assertIn(
            "snapshots[4].thread_last_errors (reset_context) expected [], "
            "got [[0, 710], [1, 710], [2, -9], [3, 710]]", errors
        )
        self.assertIn("returns[6] (get_last_error) expected 0, got -9", errors)
        self.assertEqual(report["mismatches"], ["hand_reset_twice " + error for error in errors])

    def test_large_single_utf8_trace_over_real_pipes(self):
        case = hand_cases()[3]
        case["name"] = "跨线程回放\n第二行 🚦"
        case["steps"] *= 256
        case.update(_replay(case))
        self.assertEqual(case["expected_final_snapshot"]["context_reset_count"], 512)
        report = runner.run_harness_subprocess(child_argv("ok"), [case])
        self.assertTrue(report["ok"])
        self.assertEqual(report["total_steps"], 2048)
        self.assertEqual(report["compared_steps"], 2048)
        self.assertEqual(report["mismatches"], [])
        self.assertEqual(report["scenario_failures"], {})


if __name__ == "__main__":
    unittest.main()
