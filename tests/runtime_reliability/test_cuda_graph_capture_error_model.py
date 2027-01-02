"""CPU-only tests for the stream capture error oracle."""

from collections import UserString
from pathlib import Path
import random
import re
import runpy
import unittest

from tools.cuda_graph_capture_error_model import CaptureErrorCodes, CaptureState, codes_dict


ROOT = Path(__file__).resolve().parents[2]
INVALID_VALUE = "cudaErrorInvalidValue"
UNSUPPORTED = "cudaErrorStreamCaptureUnsupported"
INVALIDATED = "cudaErrorStreamCaptureInvalidated"


# Only state changes and errors need entries. All other calls succeed in place.
_TRANSITIONS = {
    ("idle", "begin"): ("capturing", 0),
    ("capturing", "begin"): ("capturing", 901),
    ("invalidated", "begin"): ("invalidated", 901),
    ("invalidated", "record"): ("invalidated", 901),
    ("capturing", "sync"): ("invalidated", 900),
    ("invalidated", "sync"): ("invalidated", 901),
    ("idle", "end"): ("idle", 1),
    ("capturing", "end"): ("idle", 0),
    ("invalidated", "end"): ("idle", 901),
}


def _reference_step(states, stream, action):
    if action == "bad_mode":
        return 1
    previous = states[stream]
    states[stream], error = _TRANSITIONS.get((previous, action), (previous, 0))
    return error


class CaptureCodeTests(unittest.TestCase):
    def test_codes_match_cuda_types_header(self):
        header = ROOT / "include/cuda_a770/cuda_types.h"
        pairs = re.findall(
            r"^\s*(cudaSuccess|cudaErrorInvalidValue|cudaErrorStreamCapture\w+)\s*=\s*(\d+)\b",
            header.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
        declared = {name: int(value) for name, value in pairs}
        codes = codes_dict()
        self.assertTrue(codes)
        self.assertEqual(declared.pop("cudaSuccess"), CaptureErrorCodes.cudaSuccess.value)
        self.assertEqual(declared.pop(INVALID_VALUE), CaptureErrorCodes.cudaErrorInvalidValue.value)
        for name, value in declared.items():
            with self.subTest(name=name):
                self.assertEqual(codes[name], value)

    def test_all_capture_codes_match_runtime_enum(self):
        # The common header currently has no capture entries. Independently
        # check every name and value against the full CPU runtime table.
        path = ROOT / "python/cuda_a770/_cuda_error_model.py"
        runtime = runpy.run_path(str(path))["CUDA_RUNTIME_ERRORS"]
        expected = {
            name: value for value, name in runtime.items()
            if name.startswith("cudaErrorStreamCapture")
        }
        self.assertTrue(expected)
        self.assertEqual(codes_dict(), expected)

    def test_codes_dict_is_independent(self):
        codes = codes_dict()
        codes.clear()
        self.assertEqual(codes_dict()[INVALIDATED], 901)


class CaptureStateTests(unittest.TestCase):
    def setUp(self):
        self.streams = CaptureState(["a", "b"])

    def assertState(self, result, state):
        self.assertEqual(result["state"], state)
        self.assertIs(result["is_capturing"], state != "idle")
        self.assertIs(result["invalidated"], state == "invalidated")

    def assertResult(self, result, state, error=0, name=None):
        self.assertState(result, state)
        self.assertIs(result["ok"], error == 0)
        self.assertIs(type(result["error"]), int)
        self.assertEqual(result["error"], error)
        if error:
            self.assertEqual(result["error_name"], name)

    def assertIdle(self, stream):
        info = self.streams.get_capture_info(stream)
        self.assertState(info, "idle")
        self.assertEqual(info["stream"], stream)
        self.assertIsNone(info["capture_id"])
        self.assertIsNone(info["mode"])
        self.assertIsNone(info["invalidated_reason"])

    def test_stream_ids_must_be_a_nonempty_list_of_unique_names(self):
        for ids in (None, "a", ("a",), [], [""], ["a", 1], ["a", []], ["a", "a"]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                CaptureState(ids)

    def test_unknown_stream_rejected_by_each_method(self):
        for method, args in (
            (self.streams.begin_capture, ()),
            (self.streams.record_work, ("copy",)),
            (self.streams.illegal_sync_call, ()),
            (self.streams.end_capture, ()),
            (self.streams.get_capture_info, ()),
        ):
            with self.subTest(method=method.__name__), self.assertRaises(ValueError):
                method("unknown", *args)
        self.assertIdle("a")

    def test_idle_work_is_excluded_from_next_graph(self):
        result = self.streams.record_work("a", "outside")
        self.assertResult(result, "idle")
        self.assertIs(result["captured"], False)
        self.streams.begin_capture("a")
        self.assertEqual(self.streams.end_capture("a")["graph_ops"], [])

    def test_idle_sync_is_allowed(self):
        result = self.streams.illegal_sync_call("a")
        self.assertResult(result, "idle")
        self.assertIs(result["capture_poisoned"], False)
        self.assertIdle("a")

    def test_end_without_begin_returns_invalid_value(self):
        result = self.streams.end_capture("a")
        self.assertResult(result, "idle", 1, INVALID_VALUE)
        self.assertIsNone(result["graph_ops"])
        self.assertIdle("a")

    def test_bad_mode_does_not_start_capture_or_consume_id(self):
        for mode in ("", "GLOBAL", "local", None, 0, []):
            with self.subTest(mode=mode):
                result = self.streams.begin_capture("a", mode)
                self.assertResult(result, "idle", 1, INVALID_VALUE)
                self.assertIdle("a")
        self.assertEqual(self.streams.begin_capture("a")["capture_id"], 1)

    def test_bad_mode_preserves_live_session(self):
        self.streams.begin_capture("a", "relaxed")
        before = self.streams.get_capture_info("a")
        result = self.streams.begin_capture("a", "invalid")
        self.assertResult(result, "capturing", 1, INVALID_VALUE)
        self.assertEqual(self.streams.get_capture_info("a"), before)

    def test_bad_work_description_does_not_change_graph(self):
        self.streams.begin_capture("a")
        self.streams.record_work("a", "valid")
        for op in ("", 1, None, ["copy"]):
            with self.subTest(op=op), self.assertRaises(ValueError):
                self.streams.record_work("a", op)
        self.assertEqual(self.streams.end_capture("a")["graph_ops"], ["valid"])

    def test_capture_preserves_order_and_duplicate_operations(self):
        begin = self.streams.begin_capture("a")
        self.assertResult(begin, "capturing")
        info = self.streams.get_capture_info("a")
        self.assertState(info, "capturing")
        self.assertEqual(info["mode"], "global")
        self.assertEqual(info["capture_id"], begin["capture_id"])
        ops = ["copy", "kernel", "kernel", "readback"]
        for op in ops:
            work = self.streams.record_work("a", op)
            self.assertResult(work, "capturing")
            self.assertIs(work["captured"], True)
        end = self.streams.end_capture("a")
        self.assertResult(end, "idle")
        self.assertEqual(end["capture_id"], begin["capture_id"])
        self.assertEqual(end["graph_ops"], ops)
        self.assertIdle("a")

    def test_returned_graph_and_later_work_are_isolated(self):
        self.streams.begin_capture("a")
        self.streams.record_work("a", "first")
        graph = self.streams.end_capture("a")["graph_ops"]
        self.streams.record_work("a", "outside")
        self.streams.begin_capture("a")
        self.streams.record_work("a", "second")
        self.assertEqual(graph, ["first"])
        graph.append("caller edit")
        other = self.streams.end_capture("a")["graph_ops"]
        self.assertEqual(other, ["second"])
        self.assertEqual(graph, ["first", "caller edit"])

    def test_repeated_begin_preserves_active_capture(self):
        first = self.streams.begin_capture("a", "thread_local")
        self.streams.record_work("a", "before")
        before = self.streams.get_capture_info("a")
        again = self.streams.begin_capture("a", "relaxed")
        self.assertResult(again, "capturing", 901, INVALIDATED)
        self.assertEqual(self.streams.get_capture_info("a"), before)
        self.streams.record_work("a", "after")
        end = self.streams.end_capture("a")
        self.assertResult(end, "idle")
        self.assertEqual(end["capture_id"], first["capture_id"])
        self.assertEqual(end["graph_ops"], ["before", "after"])
        self.assertEqual(self.streams.begin_capture("a")["capture_id"], first["capture_id"] + 1)

    def test_sync_invalidates_capture_and_keeps_session_visible(self):
        begin = self.streams.begin_capture("a", "relaxed")
        self.streams.record_work("a", "discard")
        sync = self.streams.illegal_sync_call("a", "cudaDeviceSynchronize")
        self.assertResult(sync, "invalidated", 900, UNSUPPORTED)
        self.assertIs(sync["capture_poisoned"], True)
        info = self.streams.get_capture_info("a")
        self.assertState(info, "invalidated")
        self.assertEqual(info["mode"], "relaxed")
        self.assertEqual(info["capture_id"], begin["capture_id"])
        self.assertEqual(info["invalidated_reason"], "cudaDeviceSynchronize")

    def test_second_sync_reports_invalidated_and_keeps_first_reason(self):
        self.streams.begin_capture("a")
        self.streams.illegal_sync_call("a")
        sync = self.streams.illegal_sync_call("a", "blocking copy")
        self.assertResult(sync, "invalidated", 901, INVALIDATED)
        self.assertIs(sync["capture_poisoned"], False)
        info = self.streams.get_capture_info("a")
        self.assertEqual(info["invalidated_reason"], "cudaStreamSynchronize")

    def test_invalidated_session_rejects_further_work(self):
        self.streams.begin_capture("a")
        self.streams.illegal_sync_call("a")
        for op in ("copy", "kernel"):
            work = self.streams.record_work("a", op)
            self.assertResult(work, "invalidated", 901, INVALIDATED)
            self.assertIs(work["captured"], False)

    def test_repeated_begin_cannot_replace_invalidated_capture(self):
        self.streams.begin_capture("a", "thread_local")
        self.streams.illegal_sync_call("a", "blocking transfer")
        before = self.streams.get_capture_info("a")
        again = self.streams.begin_capture("a")
        self.assertResult(again, "invalidated", 901, INVALIDATED)
        self.assertEqual(self.streams.get_capture_info("a"), before)
        self.assertResult(self.streams.end_capture("a"), "idle", 901, INVALIDATED)

    def test_invalidated_end_discards_graph_and_restores_idle(self):
        begin = self.streams.begin_capture("a")
        self.streams.record_work("a", "discard")
        self.streams.illegal_sync_call("a")
        end = self.streams.end_capture("a")
        self.assertResult(end, "idle", 901, INVALIDATED)
        self.assertEqual(end["capture_id"], begin["capture_id"])
        self.assertIsNone(end["graph_ops"])
        self.assertIdle("a")
        self.assertResult(self.streams.end_capture("a"), "idle", 1, INVALID_VALUE)

    def test_recapture_immediately_after_failed_end(self):
        first = self.streams.begin_capture("a")
        self.streams.record_work("a", "lost")
        self.streams.illegal_sync_call("a")
        self.streams.end_capture("a")
        second = self.streams.begin_capture("a", "thread_local")
        self.assertResult(second, "capturing")
        self.assertEqual(second["capture_id"], first["capture_id"] + 1)
        self.streams.record_work("a", "fresh")
        end = self.streams.end_capture("a")
        self.assertResult(end, "idle")
        self.assertEqual(end["graph_ops"], ["fresh"])

    def test_ids_increase_across_modes_and_rounds(self):
        for expected, mode in enumerate(("global", "thread_local", "relaxed") * 2, 1):
            begin = self.streams.begin_capture("a", mode)
            self.assertIs(type(begin["capture_id"]), int)
            self.assertEqual(begin["capture_id"], expected)
            self.assertEqual(self.streams.get_capture_info("a")["mode"], mode)
            self.assertEqual(self.streams.end_capture("a")["capture_id"], expected)

    def test_concurrent_streams_have_independent_graphs_and_errors(self):
        a = self.streams.begin_capture("a")
        b = self.streams.begin_capture("b", "relaxed")
        self.assertEqual(b["capture_id"], a["capture_id"] + 1)
        self.streams.record_work("a", "a1")
        self.streams.record_work("b", "b1")
        self.streams.illegal_sync_call("a")
        self.assertState(self.streams.get_capture_info("b"), "capturing")
        self.assertResult(self.streams.record_work("b", "b2"), "capturing")
        self.assertEqual(self.streams.end_capture("b")["graph_ops"], ["b1", "b2"])
        self.assertState(self.streams.get_capture_info("a"), "invalidated")
        self.assertResult(self.streams.end_capture("a"), "idle", 901, INVALIDATED)
        self.assertIdle("b")

    def test_random_three_stream_traces_match_reference(self):
        names = ["a", "b", "c"]
        modes = ("global", "thread_local", "relaxed")
        for seed in range(1024):
            rng = random.Random(seed)
            model = CaptureState(names)
            expected = dict.fromkeys(names, "idle")
            calls = {
                "begin": lambda s: model.begin_capture(s, rng.choice(modes)),
                "bad_mode": lambda s: model.begin_capture(s, "invalid"),
                "record": lambda s: model.record_work(s, "kernel"),
                "sync": model.illegal_sync_call,
                "end": model.end_capture,
                "info": model.get_capture_info,
            }
            # Guarantee every stream sees every operation, including an invalid
            # begin, then interleave 30 more random calls before replay.
            actions = tuple(calls)
            trace = [(s, action) for s in names for action in actions]
            trace.extend((rng.choice(names), rng.choice(actions)) for _ in range(30))
            rng.shuffle(trace)
            for step, (stream, action) in enumerate(trace):
                case = (seed, step, stream, action)
                error = _reference_step(expected, stream, action)
                result = calls[action](stream)
                self.assertIs(result["ok"], error == 0, case)
                self.assertEqual(result["error"], error, case)
                self.assertIs(result["is_capturing"], expected[stream] != "idle", case)
                self.assertIs(result["invalidated"], expected[stream] == "invalidated", case)
                for name, state in expected.items():
                    info = model.get_capture_info(name)
                    self.assertIs(info["is_capturing"], state != "idle", (case, name))
                    self.assertIs(info["invalidated"], state == "invalidated", (case, name))

    def test_equal_graphs_from_separate_captures_have_distinct_lists(self):
        for ops in ([], ["copy", "kernel"]):
            with self.subTest(ops=ops):
                graphs = []
                for stream in ("a", "b", "a"):
                    self.streams.begin_capture(stream)
                    for op in ops:
                        self.streams.record_work(stream, op)
                    graph = self.streams.end_capture(stream)["graph_ops"]
                    self.assertEqual(graph, ops)
                    for previous in graphs:
                        self.assertIsNot(graph, previous)
                    graphs.append(graph)
                graphs[0].append("caller edit")
                self.assertEqual(graphs[1:], [ops, ops])

    def test_empty_or_nonadjacent_duplicate_stream_ids_are_rejected(self):
        for ids in ([], ["a", "", "c"], ["a", "b", ""], ["a", "b", "a"]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                CaptureState(ids)

    def test_all_method_flags_match_immediate_capture_info(self):
        for initial in ("idle", "capturing", "invalidated"):
            for method, args in (
                ("begin_capture", ()),
                ("begin_capture", ("bad",)),
                ("record_work", ("copy",)),
                ("illegal_sync_call", ()),
                ("end_capture", ()),
                ("get_capture_info", ()),
            ):
                with self.subTest(initial=initial, method=method, args=args):
                    model = CaptureState(["a"])
                    if initial != "idle":
                        model.begin_capture("a")
                    if initial == "invalidated":
                        model.illegal_sync_call("a")
                    self.assertState(model.get_capture_info("a"), initial)
                    result = getattr(model, method)("a", *args)
                    info = model.get_capture_info("a")
                    self.assertIs(result["is_capturing"], info["is_capturing"])
                    self.assertIs(result["invalidated"], info["invalidated"])

    def test_info_query_succeeds_even_when_session_is_invalidated(self):
        self.streams.begin_capture("a")
        self.streams.illegal_sync_call("a")
        self.assertResult(self.streams.get_capture_info("a"), "invalidated")
        self.assertResult(self.streams.end_capture("a"), "idle", 901, INVALIDATED)

    def test_non_string_equal_to_valid_mode_cannot_start_capture(self):
        result = self.streams.begin_capture("a", UserString("global"))
        self.assertResult(result, "idle", 1, INVALID_VALUE)
        self.assertIdle("a")
        self.assertEqual(self.streams.begin_capture("a")["capture_id"], 1)


if __name__ == "__main__":
    unittest.main()
