"""Offline tests of the stream policy without importing the CUDA package."""

import importlib.util
import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "python/cuda_a770/_stream_policy.py"
spec = importlib.util.spec_from_file_location(
    "_runtime_reliability_stream_policy", TARGET
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class StreamPolicyTests(unittest.TestCase):
    def setUp(self):
        self.legacy = mod.StreamSpec("D", mod.STREAM_KIND_LEGACY_DEFAULT)
        self.per_thread = mod.StreamSpec("P", mod.STREAM_KIND_PER_THREAD_DEFAULT)
        self.a = mod.StreamSpec("A", mod.STREAM_KIND_EXPLICIT)
        self.b = mod.StreamSpec("B", mod.STREAM_KIND_EXPLICIT)
        self.nb = mod.StreamSpec("NB", mod.STREAM_KIND_EXPLICIT, non_blocking=True)

    def test_flags_and_kinds_are_independent_of_handle_values(self):
        self.assertEqual(mod.CUDA_STREAM_DEFAULT, 0)
        self.assertEqual(mod.CUDA_STREAM_NON_BLOCKING, 0x1)
        self.assertEqual(mod.STREAM_KIND_LEGACY_DEFAULT, "legacy_default")
        self.assertEqual(mod.STREAM_KIND_PER_THREAD_DEFAULT, "per_thread_default")
        self.assertEqual(mod.STREAM_KIND_EXPLICIT, "explicit")
        self.assertTrue(mod.is_default_stream(self.legacy))
        self.assertTrue(mod.is_default_stream(self.per_thread))
        self.assertTrue(mod.is_blocking_stream(self.legacy))
        self.assertTrue(mod.is_blocking_stream(self.per_thread))
        self.assertTrue(mod.is_blocking_stream(self.a))
        self.assertFalse(mod.is_blocking_stream(self.nb))
        for raw_id in (0, 1, 2):
            with self.subTest(raw_id=raw_id):
                explicit = mod.StreamSpec(raw_id, "explicit")
                self.assertFalse(mod.is_default_stream(explicit))

    def test_spec_is_frozen_and_validates_identity(self):
        self.assertIs(self.a.non_blocking, False)
        self.assertEqual(self.a.priority, 0)
        with self.assertRaises(FrozenInstanceError):
            self.a.priority = -1
        with self.assertRaises(TypeError):
            mod.StreamSpec(True, "explicit")
        with self.assertRaises(TypeError):
            mod.StreamSpec(1.0, "explicit")
        with self.assertRaises(ValueError):
            mod.StreamSpec(-1, "explicit")
        with self.assertRaises(ValueError):
            mod.StreamSpec("", "explicit")
        with self.assertRaises(ValueError):
            mod.StreamSpec("A", "unknown")

    def test_spec_validates_flags_and_priority(self):
        with self.assertRaises(ValueError):
            mod.StreamSpec("D", "legacy_default", non_blocking=True)
        with self.assertRaises(ValueError):
            mod.StreamSpec("P", "per_thread_default", non_blocking=True)
        with self.assertRaises(TypeError):
            mod.StreamSpec("A", "explicit", non_blocking=1)
        with self.assertRaises(TypeError):
            mod.StreamSpec("A", "explicit", priority=False)
        with self.assertRaises(TypeError):
            mod.StreamSpec("A", "explicit", priority=-2.5)

    def test_distinct_explicit_blocking_streams_are_independent(self):
        expected = (False, "independent_explicit_streams")
        self.assertEqual(mod.streams_implicitly_sync(self.a, self.b), expected)
        self.assertEqual(mod.streams_implicitly_sync(self.b, self.a), expected)
        self.assertEqual(mod.streams_implicitly_sync(self.nb, self.a), expected)

    def test_identity_uses_both_id_and_kind(self):
        same_a = mod.StreamSpec("A", "explicit", priority=-4)
        expected = (True, "same_stream")
        self.assertEqual(mod.streams_implicitly_sync(self.a, same_a), expected)
        self.assertEqual(mod.streams_implicitly_sync(self.nb, self.nb), expected)
        self.assertEqual(mod.streams_implicitly_sync(self.legacy, self.legacy), expected)
        explicit_d = mod.StreamSpec("D", "explicit", non_blocking=True)
        self.assertEqual(
            mod.streams_implicitly_sync(self.legacy, explicit_d),
            (False, "legacy_default_exempt_non_blocking"),
        )

    def test_legacy_default_orders_only_blocking_streams_in_both_directions(self):
        ordered = (True, "legacy_default_syncs_blocking_stream")
        exempt = (False, "legacy_default_exempt_non_blocking")
        self.assertEqual(mod.streams_implicitly_sync(self.legacy, self.a), ordered)
        self.assertEqual(mod.streams_implicitly_sync(self.a, self.legacy), ordered)
        self.assertEqual(mod.streams_implicitly_sync(self.legacy, self.nb), exempt)
        self.assertEqual(mod.streams_implicitly_sync(self.nb, self.legacy), exempt)

    def test_per_thread_default_in_same_thread(self):
        ordered = (True, "per_thread_default_syncs_blocking_stream")
        exempt = (False, "per_thread_default_exempt_non_blocking")
        self.assertEqual(mod.streams_implicitly_sync(self.per_thread, self.b), ordered)
        self.assertEqual(mod.streams_implicitly_sync(self.b, self.per_thread), ordered)
        self.assertEqual(mod.streams_implicitly_sync(self.per_thread, self.nb), exempt)
        self.assertEqual(mod.streams_implicitly_sync(self.nb, self.per_thread), exempt)

    def test_legacy_reason_takes_precedence_for_mixed_defaults(self):
        expected = (True, "legacy_default_syncs_blocking_stream")
        self.assertEqual(
            mod.streams_implicitly_sync(self.legacy, self.per_thread), expected
        )
        self.assertEqual(
            mod.streams_implicitly_sync(self.per_thread, self.legacy), expected
        )

    def test_effective_priority_clamps_without_changing_request(self):
        self.assertEqual(mod.DEFAULT_PRIORITY_RANGE, (-5, 0))
        high = mod.StreamSpec("H", "explicit", priority=-99)
        low = mod.StreamSpec("L", "explicit", priority=10)
        middle = mod.StreamSpec("M", "explicit", priority=-3)
        self.assertEqual(mod.effective_priority(high), -5)
        self.assertEqual(mod.effective_priority(low), 0)
        self.assertEqual(mod.effective_priority(middle), -3)
        self.assertEqual(mod.effective_priority(high, (-8, -2)), -8)
        self.assertEqual(mod.effective_priority(low, (-8, -2)), -2)
        self.assertEqual(mod.effective_priority(middle, (-8, -2)), -3)
        self.assertEqual(mod.effective_priority(middle, (-1, -1)), -1)
        self.assertEqual(high.priority, -99)

    def test_invalid_priority_ranges(self):
        invalid = ((0, -5), (-5,), (-5, -1, 0), (-5, False), (-2.5, 0), [-5, 0], None)
        for bounds in invalid:
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                mod.effective_priority(self.a, bounds)

    def test_event_orders_non_blocking_stream_and_default_in_either_direction(self):
        self.assertEqual(
            mod.event_cross_stream_order(self.nb, self.legacy),
            {
                "ordered": True,
                "mechanism": "event_dependency",
                "edge": ["NB", "D"],
                "default_stream_rule_applies": False,
                "note": "event_record_wait_orders_regardless_of_non_blocking_flag",
            },
        )
        reverse = mod.event_cross_stream_order(self.legacy, self.nb)
        self.assertIs(reverse["ordered"], True)
        self.assertIs(reverse["default_stream_rule_applies"], False)
        self.assertEqual(reverse["edge"], ["D", "NB"])

    def test_event_requires_stream_specs_at_both_ends(self):
        with self.assertRaises(TypeError):
            mod.event_cross_stream_order("A", self.b)
        with self.assertRaises(TypeError):
            mod.event_cross_stream_order(self.a, None)

    def test_interleaved_legacy_launches_exempt_late_non_blocking_work(self):
        ops = [("A1", "A"), ("D1", "D"), ("A2", "A"), ("NB1", "NB")]
        layers = mod.plan_command_batch([self.a, self.legacy, self.nb], ops)
        layer_of = {op: i for i, layer in enumerate(layers) for op in layer}
        self.assertGreater(layer_of["D1"], layer_of["A1"])
        self.assertGreater(layer_of["A2"], layer_of["D1"])
        self.assertEqual(layer_of["NB1"], 0)
        self.assertEqual(layer_of["D1"], 1)
        self.assertEqual(layers, [["A1", "NB1"], ["D1"], ["A2"]])

    def test_default_waits_for_longest_blocking_stream_then_releases_both(self):
        streams = [self.a, self.b, self.legacy]
        ops = [
            ("B1", "B"), ("B2", "B"), ("A1", "A"), ("D1", "D"),
            ("B3", "B"), ("A2", "A"),
        ]
        self.assertEqual(
            mod.plan_command_batch(streams, ops),
            [["A1", "B1"], ["B2"], ["D1"], ["A2", "B3"]],
        )

    def test_defaults_ignore_prior_non_blocking_work_but_each_stream_is_serial(self):
        for default in (self.legacy, self.per_thread):
            with self.subTest(kind=default.kind):
                ops = [
                    ("N1", "NB"), ("N2", "NB"), ("D1", default.stream_id),
                    ("A1", "A"), ("D2", default.stream_id),
                ]
                self.assertEqual(
                    mod.plan_command_batch([default, self.nb, self.a], ops),
                    [["D1", "N1"], ["A1", "N2"], ["D2"]],
                )

    def test_empty_batch_and_distinct_string_and_integer_ids(self):
        streams = [mod.StreamSpec(1, "explicit"), mod.StreamSpec("1", "explicit")]
        self.assertEqual(mod.plan_command_batch([], []), [])
        self.assertEqual(mod.plan_command_batch(streams, []), [])
        self.assertEqual(
            mod.plan_command_batch(streams, [("Z", 1), ("A", "1"), ("Y", 1)]),
            [["A", "Z"], ["Y"]],
        )
        with self.assertRaises(TypeError):
            mod.plan_command_batch(streams, [("X", True)])

    def test_batch_rejects_duplicate_or_unknown_ids(self):
        with self.assertRaisesRegex(ValueError, "duplicate op_id"):
            mod.plan_command_batch([self.a, self.b], [("X", "A"), ("X", "B")])
        with self.assertRaisesRegex(ValueError, "unknown stream_id"):
            mod.plan_command_batch([self.a], [("X", "missing")])
        with self.assertRaisesRegex(ValueError, "duplicate stream_id"):
            mod.plan_command_batch([self.a, mod.StreamSpec("A", "legacy_default")], [])

    def test_batch_rejects_malformed_streams_and_operations(self):
        with self.assertRaises(TypeError):
            mod.plan_command_batch(["A"], [])
        with self.assertRaises(TypeError):
            mod.plan_command_batch([self.a], ["XA"])
        with self.assertRaises(ValueError):
            mod.plan_command_batch([self.a], [("X",)])
        with self.assertRaises(TypeError):
            mod.plan_command_batch([self.a], [(1, "A")])

    def test_interleaved_defaults_and_two_non_blocking_streams(self):
        x = mod.StreamSpec("X", "explicit", non_blocking=True)
        streams = [self.legacy, self.per_thread, self.a, self.b, self.nb, x]
        ops = [
            ("N1", "NB"), ("B1", "B"), ("N2", "NB"), ("A1", "A"), ("N3", "NB"),
            ("D1", "D"), ("X1", "X"), ("B2", "B"), ("N4", "NB"), ("A2", "A"),
            ("P1", "P"), ("X2", "X"), ("D2", "D"), ("X3", "X"), ("N5", "NB"),
            ("A3", "A"), ("B3", "B"), ("B4", "B"), ("X4", "X"),
            ("P2", "P"), ("N6", "NB"), ("A4", "A"),
        ]
        # D1 can start before N3. D2 follows P1 even without intervening
        # blocking work. P2 waits for B4, the longer of the two blocking paths.
        self.assertEqual(
            mod.plan_command_batch(streams, ops),
            [
                ["A1", "B1", "N1", "X1"],
                ["D1", "N2", "X2"],
                ["A2", "B2", "N3", "X3"],
                ["N4", "P1", "X4"],
                ["D2", "N5"],
                ["A3", "B3", "N6"],
                ["B4"],
                ["P2"],
                ["A4"],
            ],
        )

    def test_empty_ops_after_a_nonempty_batch(self):
        streams = [self.legacy, self.per_thread, self.a, self.nb]
        ops = [("A1", "A"), ("D1", "D"), ("N1", "NB")]
        self.assertEqual(mod.plan_command_batch(streams, ops), [["A1", "N1"], ["D1"]])
        self.assertEqual(mod.plan_command_batch(streams, []), [])

    def test_duplicate_stream_ids_rejected_before_planning(self):
        conflicting = mod.StreamSpec("A", "explicit", non_blocking=True)
        for duplicate in (self.a, conflicting):
            with self.subTest(duplicate=duplicate):
                streams = [self.a, self.legacy, duplicate]
                with self.assertRaisesRegex(ValueError, "duplicate stream_id"):
                    mod.plan_command_batch(streams, [("A1", "A")])
        zero = mod.StreamSpec(0, "legacy_default")
        with self.assertRaisesRegex(ValueError, "duplicate stream_id"):
            mod.plan_command_batch([zero, mod.StreamSpec(0, "explicit")], [])

    def test_priority_exactly_at_inclusive_endpoints(self):
        for priority in (-5, 0):
            with self.subTest(priority=priority):
                stream = mod.StreamSpec("A", "explicit", priority=priority)
                self.assertEqual(mod.effective_priority(stream), priority)
        for priority in (-8, -2):
            with self.subTest(priority=priority):
                stream = mod.StreamSpec("B", "explicit", priority=priority)
                self.assertEqual(mod.effective_priority(stream, (-8, -2)), priority)

    def test_repeated_large_batch_is_deterministic(self):
        streams = [self.b, self.a, self.legacy, self.per_thread, self.nb]
        ops = [
            (f"{key}{i}", key)
            for i in range(128)
            for key in ("B", "A", "D", "P", "NB")
        ]
        original_streams, original_ops = streams.copy(), ops.copy()
        first = mod.plan_command_batch(streams, ops)
        # Each round adds one parallel blocking layer followed by D and P.
        self.assertEqual(len(first), 128 * 3)
        self.assertEqual(first[0], ["A0", "B0", "NB0"])
        self.assertEqual(first[-1], ["P127"])
        self.assertCountEqual(
            [op for layer in first for op in layer], [op for op, _ in ops]
        )
        for _ in range(3):
            self.assertEqual(mod.plan_command_batch(streams, ops), first)
        self.assertEqual(streams, original_streams)
        self.assertEqual(ops, original_ops)


if __name__ == "__main__":
    unittest.main()
