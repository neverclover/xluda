"""CPU-only checks for stream memory operations, validation and scheduling."""

import importlib.util
import random
import unittest
from pathlib import Path


MODULE = Path(__file__).resolve().parents[2] / "tools" / "stream_memop_batch_policy.py"
spec = importlib.util.spec_from_file_location("stream_memop_batch_policy", MODULE)
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


def write(value, *, addr=0, bits=32, **fields):
    return {"type": f"write{bits}", "addr": addr, "value": value, **fields}


def wait(value, *, addr=0, bits=32, cond="eq", **fields):
    return {"type": f"wait{bits}", "addr": addr, "value": value, "cond": cond, **fields}


class ConditionTests(unittest.TestCase):
    def test_flags_and_unsigned_comparisons(self):
        self.assertEqual(policy.CONDITION_FLAGS, {"eq": 1, "neq": 2, "lte": 3, "gte": 4})
        for cond, expected in (
            ("eq", (False, True, False)),
            ("neq", (True, False, True)),
            ("lte", (True, True, False)),
            ("gte", (False, True, True)),
        ):
            with self.subTest(cond=cond):
                actual = tuple(
                    policy.evaluate_condition(value, cond, 1)
                    for value in (0, 1, 0xFFFFFFFF)
                )
                self.assertEqual(actual, expected)

    def test_mask_applies_to_both_operands_before_comparison(self):
        for current, cond, target, mask, expected in (
            (0xF5, "eq", 0x15, 0xF, True),
            (0xF5, "neq", 0x15, 0xF, False),
            (0xF1, "lte", 0x12, 0xF, True),
            (0x12, "gte", 0xF1, 0xF, True),
            (0xFFFFFFFF, "eq", 0, 0, True),
            (0, "neq", 0xFFFFFFFF, 0xFFFFFFFF, True),
        ):
            with self.subTest(cond=cond, mask=mask):
                result = policy.evaluate_condition(current, cond, target, mask)
                self.assertIs(result, expected)

    def test_bad_values_are_rejected_even_if_masked_out(self):
        for value in (-1, 2**32, True, False, 1.5, "1", []):
            for position in (0, 2, 3):
                args = [0, "eq", 0, 0]
                args[position] = value
                with self.subTest(position=position, value=value):
                    with self.assertRaises(ValueError):
                        policy.evaluate_condition(*args)

    def test_bad_conditions_raise_value_error(self):
        for cond in ("gt", "EQ", 1, None, []):
            with self.subTest(cond=cond), self.assertRaises(ValueError):
                policy.evaluate_condition(0, cond, 0)


class ValidationTests(unittest.TestCase):
    def test_exact_fields_and_types(self):
        invalid = [
            None, [], {}, {"type": []}, write(1, type="write16"),
            write(1, cond="eq"), wait(1, mask=1), write(1, extra=0),
            wait(1, cond="lt"), wait(1, cond=[]), wait(1, cond=1),
        ]
        for field in ("type", "addr", "value", "cond"):
            op = wait(1)
            del op[field]
            invalid.append(op)
        for op in invalid:
            with self.subTest(op=op):
                self.assertTrue(policy.validate_op(op))

    def test_address_alignment_depends_on_width(self):
        for make_op in (write, wait):
            for bits, size in ((32, 4), (64, 8)):
                with self.subTest(kind=make_op.__name__, bits=bits):
                    self.assertEqual(policy.validate_op(make_op(1, addr=size, bits=bits)), [])
                    errors = policy.validate_op(make_op(1, addr=size // 2, bits=bits))
                    self.assertTrue(any("alignment" in error for error in errors))

    def test_unsigned_fields_exclude_booleans_and_non_integers(self):
        for field in ("addr", "value", "flags"):
            for bad in (-8, True, False, 0.0, "0", None):
                with self.subTest(field=field, bad=bad):
                    op = wait(0, bits=64)
                    op[field] = bad
                    self.assertTrue(policy.validate_op(op))

    def test_value_bounds_for_writes_and_waits(self):
        for make_op in (write, wait):
            for bits in (32, 64):
                with self.subTest(kind=make_op.__name__, bits=bits):
                    for value in (0, 2**bits - 1):
                        self.assertEqual(policy.validate_op(make_op(value, bits=bits)), [])
                    for value in (-1, 2**bits):
                        self.assertTrue(policy.validate_op(make_op(value, bits=bits)))

    def test_only_waits_accept_flush_and_no_other_bits(self):
        for bits in (32, 64):
            with self.subTest(bits=bits):
                self.assertEqual(policy.validate_op(write(0, bits=bits, flags=0)), [])
                self.assertTrue(policy.validate_op(write(0, bits=bits, flags=1)))
                for flags in (0, 1):
                    self.assertEqual(policy.validate_op(wait(0, bits=bits, flags=flags)), [])
                for flags in (2, 3, 0x80000000, 0xFFFFFFFF, 2**32):
                    self.assertTrue(policy.validate_op(wait(0, bits=bits, flags=flags)))
                    self.assertTrue(policy.validate_op(write(0, bits=bits, flags=flags)))

    def test_batch_container_and_size_checked_before_elements(self):
        for ops in (None, (), [], [None, None]):
            with self.subTest(ops=ops):
                errors = policy.validate_batch(ops, max_ops=1)
                self.assertEqual(len(errors), 1)
                self.assertFalse(errors[0].startswith("["))
        self.assertIn("CUDA_ERROR_INVALID_VALUE", policy.validate_batch([])[0])
        self.assertEqual(policy.validate_batch([write(0)] * 1024), [])
        self.assertTrue(policy.validate_batch([write(0)] * 1025))

    def test_batch_keeps_all_errors_in_index_order(self):
        ops = [write(0), wait(-1, addr=2), write(1), write(0, flags=1)]
        self.assertEqual(
            policy.validate_batch(ops),
            [f"[1] {error}" for error in policy.validate_op(ops[1])]
            + [f"[3] {error}" for error in policy.validate_op(ops[3])],
        )
        self.assertEqual(len(policy.validate_batch(ops)), 3)

    def test_limits_require_positive_integers(self):
        for bad in (0, -1, True, False, None, 1.0, "1"):
            with self.subTest(limit=bad):
                with self.assertRaises(ValueError):
                    policy.validate_batch([write(1)], max_ops=bad)
                with self.assertRaises(ValueError):
                    policy.simulate_batch({}, [write(1)], max_steps=bad)


class BatchTests(unittest.TestCase):
    def test_later_error_prevents_all_writes(self):
        initial = {0: 9}
        ops = [write(1), wait(1, bits=64, addr=4), write(-1)]
        result = policy.simulate_batch(initial, ops)
        self.assertEqual(result, {
            "ok": False, "executed_ops": 0, "error_index": 1,
            "errors": policy.validate_batch(ops), "memory": {0: 9},
            "steps": 0, "timed_out": False,
        })
        self.assertIsNot(result["memory"], initial)
        self.assertEqual(initial, {0: 9})

    def test_top_level_errors_have_no_operation_index(self):
        for ops in (None, [], [write(1)] * 1025):
            with self.subTest(size=len(ops) if ops is not None else None):
                result = policy.simulate_batch({}, ops)
                self.assertFalse(result["ok"])
                self.assertEqual(result["error_index"], -1)
                self.assertEqual(result["steps"], 0)
                self.assertEqual(result["memory"], {})

    def test_write_then_wait_succeeds_without_mutating_inputs(self):
        initial = {0: 2, 4: 8}
        ops = [write(7), wait(7, flags=1)]
        result = policy.simulate_batch(initial, ops)
        self.assertEqual(result, {
            "ok": True, "executed_ops": 2, "error_index": -1, "errors": [],
            "memory": {0: 7, 4: 8}, "steps": 2, "timed_out": False,
        })
        self.assertEqual(initial, {0: 2, 4: 8})
        self.assertEqual(ops, [write(7), wait(7, flags=1)])

    def test_blocked_wait_prevents_later_write_and_keeps_prior_write(self):
        ops = [write(3), wait(7), write(7)]
        result = policy.simulate_batch({0: 2}, ops)
        self.assertEqual(result, {
            "ok": False, "executed_ops": 1, "error_index": 1,
            "errors": ["blocked_wait_at_index_1"], "memory": {0: 3},
            "steps": 2, "timed_out": True,
        })

    def test_unwritten_memory_reads_zero_without_insertion(self):
        result = policy.simulate_batch({}, [wait(0), wait(0, addr=8, bits=64)])
        self.assertTrue(result["ok"])
        self.assertEqual(result["memory"], {})

    def test_wait_width_controls_which_bits_are_compared(self):
        high = 2**64 - 1
        ops = [
            write(high, bits=64), wait(high, bits=64), wait(0xFFFFFFFF),
            wait(2**32, bits=64, cond="gte"), wait(0xFFFFFFFF, bits=64, cond="neq"),
            write(0, bits=64), wait(0, bits=64, cond="lte"),
        ]
        result = policy.simulate_batch({}, ops)
        self.assertTrue(result["ok"])
        self.assertEqual(result["executed_ops"], len(ops))
        self.assertEqual(result["memory"], {0: 0})
        blocked = policy.simulate_batch({0: high}, [wait(0xFFFFFFFF, bits=64)])
        self.assertTrue(blocked["timed_out"])


class InterleavedTests(unittest.TestCase):
    def test_other_stream_write_allows_scheduled_retry_to_complete(self):
        initial = {0: 0}
        streams = {"A": [wait(7), write(8, addr=4)], "B": [write(7)]}
        schedule = [("A", 0), ("B", 0), ("A", 0), ("A", 1)]
        result = policy.simulate_interleaved(initial, streams, schedule)
        self.assertEqual(result, {
            "ok": True, "all_streams_completed": True,
            "remaining_ops": {"A": 0, "B": 0}, "waiting_streams": [],
            "memory": {0: 7, 4: 8}, "executed_total": 3,
        })
        self.assertEqual(initial, {0: 0})

    def test_failed_retries_idle_and_write_does_not_advance_waiter(self):
        streams = {"B": [wait(9)], "A": [wait(7)], "C": [write(7)]}
        schedule = [("B", 0), ("A", 0), ("A", 0), ("C", 0), ("B", 0)]
        result = policy.simulate_interleaved({}, streams, schedule)
        self.assertEqual(result, {
            "ok": False, "all_streams_completed": False,
            "remaining_ops": {"B": 1, "A": 1, "C": 0},
            "waiting_streams": ["A", "B"], "memory": {0: 7}, "executed_total": 1,
        })

    def test_successful_retry_only_consumes_the_wait(self):
        value = 2**63 + 5
        streams = {"A": [wait(value, bits=64), write(4)], "B": [write(value, bits=64)]}
        schedule = [("A", 0), ("A", 0), ("B", 0), ("A", 0)]
        result = policy.simulate_interleaved({0: 5}, streams, schedule)
        self.assertFalse(result["ok"])
        self.assertEqual(result["waiting_streams"], [])
        self.assertEqual(result["remaining_ops"], {"A": 1, "B": 0})
        self.assertEqual(result["executed_total"], 2)
        self.assertEqual(result["memory"], {0: value})

    def test_retry_reads_latest_value_at_nonzero_wait_index(self):
        streams = {"A": [write(1), wait(7)], "B": [write(7), write(9), write(7)]}
        schedule = [("A", 0), ("A", 1), ("B", 0), ("B", 1), ("A", 1)]
        stalled = policy.simulate_interleaved({}, streams, schedule)
        self.assertEqual(stalled["waiting_streams"], ["A"])
        self.assertEqual(stalled["remaining_ops"], {"A": 1, "B": 1})
        self.assertEqual(stalled["memory"], {0: 9})
        schedule.extend([("B", 2), ("A", 1)])
        self.assertTrue(policy.simulate_interleaved({}, streams, schedule)["ok"])

    def test_invalid_unscheduled_stream_prevents_all_writes(self):
        initial = {0: 2}
        streams = {"A": [write(4)], "B": [wait(1, flags=2)]}
        result = policy.simulate_interleaved(initial, streams, [("A", 0)])
        self.assertFalse(result["ok"])
        self.assertFalse(result["all_streams_completed"])
        self.assertEqual(result["executed_total"], 0)
        self.assertEqual(result["remaining_ops"], {"A": 1, "B": 1})
        self.assertEqual(result["memory"], {0: 2})
        self.assertIsNot(result["memory"], initial)

    def test_rejects_jumps_replays_and_invalid_references(self):
        streams = {"A": [write(0), wait(0)]}
        for schedule in (
            [("A", 1)], [("A", 0), ("A", 0)], [("A", -1)], [("A", 2)],
            [("B", 0)], [("A", False)], [("A", 0.0)], [("A",)],
        ):
            with self.subTest(schedule=schedule), self.assertRaises(ValueError):
                policy.simulate_interleaved({}, streams, schedule)

    def test_suspended_stream_cannot_skip_retry_even_after_matching_write(self):
        streams = {"A": [wait(1), write(2)], "B": [write(1)]}
        for prefix in ([("A", 0)], [("A", 0), ("B", 0)]):
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                policy.simulate_interleaved({}, streams, prefix + [("A", 1)])

    def test_empty_streams_and_unscheduled_operations(self):
        self.assertTrue(policy.simulate_interleaved({}, {"A": []}, [])["ok"])
        result = policy.simulate_interleaved({}, {"A": [], "B": [wait(0)]}, [])
        self.assertFalse(result["ok"])
        self.assertEqual(result["remaining_ops"], {"A": 0, "B": 1})
        self.assertEqual(result["waiting_streams"], [])


class BoundaryAndStressTests(unittest.TestCase):
    def test_random_batches_match_direct_memory_updates(self):
        rng = random.Random(731)
        for case in range(512):
            initial = {0: rng.getrandbits(64), 64: rng.getrandbits(32)}
            expected = initial.copy()
            ops = []
            for _ in range(rng.randint(1, 32)):
                bits = rng.choice((32, 64))
                addr = rng.randrange(0, 64, bits // 8)
                value = rng.getrandbits(bits)
                ops.append(write(value, addr=addr, bits=bits))
                expected[addr] = value

            # Check every address at each legal width, including overwritten values.
            for addr, value in expected.items():
                if addr % 8 == 0:
                    ops.append(wait(value, addr=addr, bits=64))
                ops.append(wait(value % 2**32, addr=addr, flags=rng.randrange(2)))

            with self.subTest(case=case):
                result = policy.simulate_batch(initial, ops)
                self.assertEqual(result, {
                    "ok": True, "executed_ops": len(ops), "error_index": -1,
                    "errors": [], "memory": expected, "steps": len(ops), "timed_out": False,
                })
                # Changing one expected bit must block the trailing write.
                mismatch = wait(expected[0] ^ 1, addr=0, bits=64)
                blocked = policy.simulate_batch(initial, ops + [mismatch, write(1, addr=72)])
                self.assertTrue(blocked["timed_out"])
                self.assertEqual(blocked["error_index"], len(ops))
                self.assertEqual(blocked["executed_ops"], len(ops))
                self.assertEqual(blocked["memory"], expected)

    def test_only_waiters_at_the_written_address_can_resume(self):
        streams = {
            "C": [write(55), wait(7, addr=24, bits=64)],
            "B": [wait(7, addr=16), write(8, addr=32)],
            "A": [wait(7, addr=8), write(9, addr=40)],
            "producer": [write(7, addr=16)],
        }
        schedule = [
            ("C", 0), ("C", 1), ("B", 0), ("A", 0), ("producer", 0),
            ("A", 0), ("B", 0), ("B", 1), ("C", 1),
        ]
        result = policy.simulate_interleaved({}, streams, schedule)
        self.assertEqual(result, {
            "ok": False, "all_streams_completed": False,
            "remaining_ops": {"A": 2, "B": 0, "C": 1, "producer": 0},
            "waiting_streams": ["A", "C"], "executed_total": 4,
            "memory": {0: 55, 16: 7, 32: 8},
        })

    def test_address_zero_is_aligned_for_both_widths(self):
        for bits in (32, 64):
            with self.subTest(bits=bits):
                value = 2**bits - 1
                ops = [write(value, addr=0, bits=bits), wait(value, addr=0, bits=bits)]
                self.assertEqual(policy.validate_batch(ops), [])
                result = policy.simulate_batch({}, ops)
                self.assertTrue(result["ok"])
                self.assertEqual(result["executed_ops"], 2)
                self.assertEqual(result["memory"], {0: value})

    def test_misaligned_last_op_rejects_entire_full_batch(self):
        prefix = [write(i, addr=0) for i in range(1023)]
        for make_op in (write, wait):
            for bits, addr in ((32, 2), (64, 4)):
                with self.subTest(kind=make_op.__name__, bits=bits, addr=addr):
                    bad = make_op(7, addr=addr, bits=bits)
                    initial = {0: 99}
                    result = policy.simulate_batch(initial, prefix + [bad])
                    self.assertFalse(result["ok"])
                    self.assertFalse(result["timed_out"])
                    self.assertEqual(result["error_index"], 1023)
                    self.assertIn("alignment", result["errors"][0])
                    self.assertEqual(result["executed_ops"], 0)
                    self.assertEqual(result["steps"], 0)
                    self.assertEqual(result["memory"], {0: 99})
                    self.assertEqual(initial, {0: 99})

    def test_wait_conditions_are_case_sensitive_at_validation(self):
        for bits in (32, 64):
            for cond in ("EQ", "Neq", "lTe", "GTE"):
                with self.subTest(bits=bits, cond=cond):
                    bad = wait(1, bits=bits, cond=cond)
                    self.assertTrue(any("cond" in error for error in policy.validate_op(bad)))
                    result = policy.simulate_batch({}, [write(1), bad])
                    self.assertEqual(result["error_index"], 1)
                    self.assertEqual(result["executed_ops"], 0)
                    self.assertFalse(result["timed_out"])
                    self.assertEqual(result["memory"], {})

    def test_large_integer_field_name_returns_validation_error(self):
        bad = write(7)
        bad[10**5000] = 1
        errors = policy.validate_op(bad)
        self.assertEqual(len(errors), 1)
        self.assertIn("field", errors[0])
        result = policy.simulate_batch({0: 9}, [write(1), bad])
        self.assertEqual(result["errors"], [f"[1] {errors[0]}"])
        self.assertEqual(result["executed_ops"], 0)
        self.assertEqual(result["memory"], {0: 9})


if __name__ == "__main__":
    unittest.main()
