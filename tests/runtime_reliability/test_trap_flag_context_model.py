"""CPU checks for the shared trap flag and per-thread last-error model."""

import importlib.util
import random
import unittest
from concurrent.futures import ThreadPoolExecutor
from enum import Enum, IntEnum
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock


TARGET = Path(__file__).resolve().parents[2] / "tools/trap_flag_context_model.py"
spec = importlib.util.spec_from_file_location("trap_flag_context_model", TARGET)
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)
TrapContextModel = model.TrapContextModel
TrapSystem = model.TrapSystem


class TrapContextTests(unittest.TestCase):
    def setUp(self):
        self.ctx = TrapContextModel("A", trap_return_code=91)

    def test_initial_state_and_successful_sync(self):
        self.assertEqual(
            self.ctx.snapshot(),
            {
                "context_id": "A",
                "trap_flag": 0,
                "trap_return_code": 91,
                "sticky_policy": "context_sticky",
                "thread_last_errors": {},
                "trap_event_count": 0,
                "context_reset_count": 0,
                "sync_calls_count": 0,
            },
        )
        self.assertEqual(self.ctx.get_last_error(), 0)
        self.assertEqual(self.ctx.sync(), 0)
        self.assertEqual(self.ctx.sync_calls_count, 1)

    def test_first_raw_code_wins_but_each_writer_records_mapped_error(self):
        ctx = self.ctx
        self.assertIs(ctx.device_trap(33, thread_id=1), True)
        self.assertIs(ctx.device_trap(44, thread_id=2), False)
        self.assertEqual(ctx.trap_flag, 33)
        self.assertEqual(ctx.trap_event_count, 2)
        self.assertEqual(ctx.peek_last_error(1), 91)
        self.assertEqual(ctx.peek_last_error(2), 91)
        self.assertEqual(ctx.sync(), 91)
        self.assertEqual(ctx.trap_flag, 33)

    def test_repeated_sync_is_sticky_across_threads(self):
        self.ctx.device_trap(7)
        for count, thread_id in enumerate((0, 0, 1, 2, -1, 0), start=1):
            self.assertEqual(self.ctx.sync(thread_id=thread_id), 91)
            self.assertEqual(self.ctx.sync_calls_count, count)
            self.assertEqual(self.ctx.trap_flag, 7)
        self.assertEqual(self.ctx.peek_last_error(1), 0)

    def test_get_clears_thread_error_but_next_sync_still_fails(self):
        ctx = self.ctx
        ctx.device_trap(13)
        self.assertEqual(ctx.get_last_error(), 91)
        self.assertEqual(ctx.peek_last_error(), 0)
        self.assertEqual(ctx.sync(), 91)
        self.assertEqual(ctx.get_last_error(), 0)
        self.assertEqual(ctx.trap_flag, 13)
        self.assertFalse(ctx.device_trap(14))
        self.assertEqual(ctx.get_last_error(), 91)
        self.assertEqual(ctx.trap_flag, 13)

    def test_peek_does_not_consume_or_create_slots(self):
        self.ctx.set_last_error(-8)
        before = self.ctx.snapshot()
        self.assertEqual(self.ctx.peek_last_error(), -8)
        self.assertEqual(self.ctx.peek_last_error(), -8)
        self.assertEqual(self.ctx.peek_last_error(7), 0)
        self.assertEqual(self.ctx.snapshot(), before)
        self.assertEqual(self.ctx.get_last_error(), -8)
        self.assertEqual(self.ctx.get_last_error(), 0)

    def test_thread_local_get_is_isolated_from_other_slots(self):
        ctx = self.ctx
        ctx.device_trap(35, thread_id=1)
        ctx.set_last_error(16, thread_id=2)
        self.assertEqual(ctx.peek_last_error(1), 91)
        self.assertEqual(ctx.get_last_error(1), 91)
        self.assertEqual(ctx.peek_last_error(1), 0)
        self.assertEqual(ctx.peek_last_error(2), 16)
        self.assertEqual(ctx.sync(thread_id=2), 91)
        self.assertEqual(ctx.get_last_error(2), 16)
        self.assertEqual(ctx.sync(thread_id=1), 91)
        self.assertEqual(ctx.snapshot()["thread_last_errors"], {})

    def test_runtime_error_writes_are_independent_of_flag(self):
        ctx = self.ctx
        self.assertIsNone(ctx.set_last_error(12))
        self.assertEqual(ctx.sync(), 0)
        self.assertEqual(ctx.peek_last_error(), 12)
        ctx.device_trap(3)
        self.assertEqual(ctx.peek_last_error(), 91)
        ctx.set_last_error(-5)
        self.assertEqual(ctx.peek_last_error(), -5)
        self.assertEqual(ctx.trap_flag, 3)
        ctx.set_last_error(0)
        self.assertEqual(ctx.snapshot()["thread_last_errors"], {})
        self.assertEqual(ctx.sync(), 91)

    def test_clear_on_sync_preserves_slots_and_allows_another_winner(self):
        ctx = TrapContextModel(0, trap_return_code=-31, sticky_policy="clear_on_sync")
        self.assertTrue(ctx.device_trap(-7, thread_id=1))
        self.assertFalse(ctx.device_trap(8, thread_id=2))
        ctx.set_last_error(15, thread_id=3)
        self.assertEqual(ctx.sync(thread_id=3), -31)
        self.assertEqual(ctx.trap_flag, 0)
        self.assertEqual(ctx.sync(thread_id=1), 0)
        self.assertEqual(ctx.snapshot()["thread_last_errors"], {1: -31, 2: -31, 3: 15})
        self.assertTrue(ctx.device_trap(19))
        self.assertEqual(ctx.trap_flag, 19)
        self.assertEqual(ctx.sync(), -31)
        self.assertEqual(ctx.sync(), 0)
        self.assertEqual(ctx.trap_event_count, 3)
        self.assertEqual(ctx.sync_calls_count, 4)

    def test_reset_clears_all_slots_and_preserves_history(self):
        ctx = self.ctx
        ctx.sync()
        ctx.device_trap(19, thread_id=1)
        ctx.device_trap(21, thread_id=2)
        ctx.set_last_error(-11)
        self.assertEqual(ctx.sync(), 91)
        self.assertIsNone(ctx.reset_context())
        self.assertEqual(ctx.trap_flag, 0)
        self.assertEqual(ctx.snapshot()["thread_last_errors"], {})
        for thread_id in (0, 1, 2):
            self.assertEqual(ctx.peek_last_error(thread_id), 0)
        self.assertEqual(ctx.trap_event_count, 2)
        self.assertEqual(ctx.sync_calls_count, 2)
        self.assertEqual(ctx.context_reset_count, 1)
        self.assertEqual(ctx.sync(), 0)
        ctx.reset_context()
        self.assertEqual(ctx.context_reset_count, 2)
        self.assertEqual(ctx.sync_calls_count, 3)
        self.assertTrue(ctx.device_trap(23))
        self.assertEqual(ctx.trap_event_count, 3)
        self.assertEqual(ctx.trap_flag, 23)

    def test_snapshot_is_detached_and_sorted_by_thread_id(self):
        self.ctx.device_trap(11, thread_id=10)
        self.ctx.set_last_error(5, thread_id=-1)
        self.ctx.set_last_error(8, thread_id=2)
        snapshot = self.ctx.snapshot()
        self.assertEqual(list(snapshot["thread_last_errors"]), [-1, 2, 10])
        snapshot["thread_last_errors"].clear()
        snapshot["thread_last_errors"][4] = 52
        snapshot["trap_flag"] = 0
        snapshot["trap_event_count"] = 999
        fresh = self.ctx.snapshot()
        self.assertEqual(fresh["thread_last_errors"], {-1: 5, 2: 8, 10: 91})
        self.assertEqual(fresh["trap_flag"], 11)
        self.assertEqual(fresh["trap_event_count"], 1)
        self.ctx.reset_context()
        self.assertEqual(fresh["thread_last_errors"][10], 91)

    def test_simultaneous_writers_claim_exactly_one_flag(self):
        workers = 8
        start = Barrier(workers, timeout=30)
        system = TrapSystem(trap_return_code=27)

        def write(thread_id):
            start.wait()
            ctx = system.get_context("shared")
            won = ctx.device_trap(100 + thread_id, thread_id=thread_id)
            return ctx, won

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(write, range(workers)))
        ctx = system.get_context("shared")
        self.assertTrue(all(instance is ctx for instance, _ in results))
        winners = [i for i, (_, won) in enumerate(results) if won]
        self.assertEqual(len(winners), 1)
        self.assertEqual(ctx.trap_flag, 100 + winners[0])
        self.assertEqual(ctx.trap_event_count, workers)
        self.assertEqual(
            ctx.snapshot()["thread_last_errors"], dict.fromkeys(range(workers), 27)
        )

    def test_simultaneous_sync_consumes_nonsticky_flag_once(self):
        ctx = TrapContextModel(0, trap_return_code=53, sticky_policy="clear_on_sync")
        ctx.device_trap(11)
        workers = 8
        start = Barrier(workers, timeout=30)

        def synchronize(thread_id):
            start.wait()
            return ctx.sync(thread_id=thread_id)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(synchronize, range(workers)))
        self.assertCountEqual(results, [53] + [0] * (workers - 1))
        self.assertEqual(ctx.sync_calls_count, workers)
        self.assertEqual(ctx.trap_flag, 0)
        self.assertEqual(ctx.peek_last_error(), 53)


class TrapSystemTests(unittest.TestCase):
    def test_string_subclasses_preserve_id_equality_and_plain_snapshots(self):
        class Name(str, Enum):
            A = "A"
            POLICY = "context_sticky"

        system = TrapSystem(trap_return_code=8, sticky_policy=Name.POLICY)
        ctx = system.get_context(Name.A)
        self.assertIs(ctx, system.get_context("A"))
        self.assertEqual(system.context_ids(), ["A"])
        snapshot = ctx.snapshot()
        self.assertIs(type(snapshot["context_id"]), str)
        self.assertIs(type(snapshot["sticky_policy"]), str)
        self.assertEqual(snapshot["sticky_policy"], "context_sticky")

    def test_empty_registry_and_sorted_mixed_ids(self):
        system = TrapSystem(trap_return_code=39)
        self.assertEqual(system.context_ids(), [])
        self.assertEqual(system.sync_all(), {})
        self.assertIsNone(system.reset_all())
        for context_id in ("B", 10, "A", -1, 2, "2"):
            system.get_context(context_id)
        ids = system.context_ids()
        self.assertEqual(ids, [-1, 2, 10, "2", "A", "B"])
        self.assertEqual(list(system.sync_all()), ids)
        ids.clear()
        self.assertEqual(system.context_ids(), [-1, 2, 10, "2", "A", "B"])

    def test_lookup_reuses_only_the_same_context(self):
        system = TrapSystem(trap_return_code=47)
        a = system.get_context("A")
        b = system.get_context("B")
        self.assertIsNot(a, b)
        a.device_trap(88, thread_id=1)
        self.assertIs(system.get_context("A"), a)
        self.assertEqual(system.get_context("A").sync(), 47)
        self.assertEqual(b.sync(), 0)
        self.assertEqual(b.peek_last_error(1), 0)
        self.assertEqual(b.trap_event_count, 0)
        b.reset_context()
        self.assertEqual(a.sync(), 47)
        self.assertEqual(a.context_reset_count, 0)

    def test_sync_all_and_reset_all_keep_identity_and_counters(self):
        system = TrapSystem(trap_return_code=9)
        b = system.get_context("B")
        a = system.get_context("A")
        a.device_trap(20)
        b.set_last_error(48)
        b.sync()
        self.assertEqual(system.sync_all(), {"A": 9, "B": 0})
        self.assertEqual(system.sync_all(), {"A": 9, "B": 0})
        self.assertEqual((a.sync_calls_count, b.sync_calls_count), (2, 3))
        self.assertIsNone(system.reset_all())
        self.assertEqual(system.context_ids(), ["A", "B"])
        self.assertIs(system.get_context("A"), a)
        self.assertIs(system.get_context("B"), b)
        for ctx in (a, b):
            self.assertEqual(ctx.context_reset_count, 1)
            self.assertEqual(ctx.peek_last_error(), 0)
        self.assertEqual((a.trap_event_count, b.trap_event_count), (1, 0))
        self.assertEqual(system.sync_all(), {"A": 0, "B": 0})
        self.assertEqual((a.sync_calls_count, b.sync_calls_count), (3, 4))

    def test_sync_all_applies_clear_on_sync_to_each_context(self):
        system = TrapSystem(trap_return_code=65, sticky_policy="clear_on_sync")
        a = system.get_context(0)
        b = system.get_context(1)
        a.device_trap(3)
        b.device_trap(4)
        self.assertEqual(system.sync_all(), {0: 65, 1: 65})
        self.assertEqual(system.sync_all(), {0: 0, 1: 0})
        self.assertEqual((a.get_last_error(), b.get_last_error()), (65, 65))
        self.assertEqual((a.sync_calls_count, b.sync_calls_count), (2, 2))


class ValidationTests(unittest.TestCase):
    def test_integer_subclasses_are_valid_ids_but_trap_codes_require_exact_int(self):
        class Index(IntEnum):
            ONE = 1

        system = TrapSystem(trap_return_code=-1)
        ctx = system.get_context(Index.ONE)
        self.assertIs(ctx, system.get_context(1))
        ctx.set_last_error(Index.ONE, thread_id=Index.ONE)
        self.assertEqual(ctx.peek_last_error(1), 1)
        with self.assertRaises(ValueError):
            ctx.device_trap(Index.ONE)
        with self.assertRaises(ValueError):
            TrapSystem(trap_return_code=Index.ONE)
        self.assertEqual(ctx.trap_event_count, 0)

    def test_return_code_and_policy_checked_before_lazy_creation(self):
        for constructor, args in ((TrapContextModel, ("A",)), (TrapSystem, ())):
            for code in (0, False, True, 1.0, "3", None):
                with self.subTest(constructor=constructor, code=code):
                    with self.assertRaises(ValueError):
                        constructor(*args, trap_return_code=code)
            for policy in ("", "sticky", "CLEAR_ON_SYNC", None, [], True):
                with self.subTest(constructor=constructor, policy=policy):
                    with self.assertRaises(ValueError):
                        constructor(*args, trap_return_code=3, sticky_policy=policy)

    def test_invalid_context_id_cannot_alias_existing_context(self):
        system = TrapSystem(trap_return_code=17)
        system.get_context(0)
        system.get_context(1)
        for invalid in ("", True, False, 1.0, None, []):
            with self.subTest(context_id=invalid):
                with self.assertRaises(ValueError):
                    TrapContextModel(invalid, trap_return_code=17)
                with self.assertRaises(ValueError):
                    system.get_context(invalid)
                self.assertEqual(system.context_ids(), [0, 1])

    def test_invalid_codes_cannot_modify_flag_slots_or_counters(self):
        ctx = TrapContextModel(1, trap_return_code=7)
        ctx.set_last_error(5)
        before = ctx.snapshot()
        with self.assertRaises(ValueError):
            ctx.device_trap(0)
        self.assertEqual(ctx.snapshot(), before)
        for code in (True, False, 4.0, None, "5"):
            for method in (ctx.device_trap, ctx.set_last_error):
                with self.subTest(method=method, code=code):
                    with self.assertRaises(ValueError):
                        method(code)
                    self.assertEqual(ctx.snapshot(), before)

    def test_invalid_thread_id_has_no_side_effects(self):
        ctx = TrapContextModel("A", trap_return_code=17, sticky_policy="clear_on_sync")
        ctx.device_trap(33, thread_id=1)
        before = ctx.snapshot()
        for method, args in (
            (ctx.device_trap, (8,)),
            (ctx.sync, ()),
            (ctx.get_last_error, ()),
            (ctx.peek_last_error, ()),
            (ctx.set_last_error, (0,)),
        ):
            for invalid in (True, False, 1.0, None, "0", []):
                with self.subTest(method=method, thread_id=invalid):
                    with self.assertRaises(ValueError):
                        method(*args, thread_id=invalid)
                    self.assertEqual(ctx.snapshot(), before)


def reference_step(state, operation, thread_id, code, policy, mapped_error):
    """Replay one operation using explicit zero slots for all four threads."""
    slots = state["slots"]
    if operation == "device_trap":
        state["events"] += 1
        first = state["flag"] == 0
        if first:
            state["flag"] = code
        slots[thread_id] = mapped_error
        return first
    if operation == "sync":
        state["syncs"] += 1
        result = mapped_error if state["flag"] else 0
        if policy == "clear_on_sync":
            state["flag"] = 0
        return result
    if operation == "get_last_error":
        result = slots[thread_id]
        slots[thread_id] = 0
        return result
    if operation == "peek_last_error":
        return slots[thread_id]
    if operation == "set_last_error":
        slots[thread_id] = code
        return None
    if operation == "reset_context":
        state["flag"] = 0
        state["slots"] = dict.fromkeys(range(4), 0)
        state["resets"] += 1
        return None
    raise AssertionError(operation)


class RandomTraceTests(unittest.TestCase):
    def test_seeded_2000_steps_three_contexts_four_threads(self):
        rng = random.Random(20270101)
        operations = (
            "device_trap", "sync", "get_last_error", "peek_last_error",
            "set_last_error", "reset_context",
        )
        ids = ("A", "B", "C")
        trace = []
        for _ in range(2000):
            context_id = rng.choice(ids)
            thread_id = rng.randrange(4)
            operation = rng.choice(operations)
            code = None
            if operation == "device_trap":
                code = rng.choice((-1, 1)) * rng.randint(1, 255)
            elif operation == "set_last_error":
                code = rng.randint(-5, 5)
            trace.append((context_id, thread_id, operation, code))

        for policy in ("context_sticky", "clear_on_sync"):
            system = TrapSystem(trap_return_code=73, sticky_policy=policy)
            contexts = {key: system.get_context(key) for key in ids}
            states = {
                key: {
                    "flag": 0,
                    "slots": dict.fromkeys(range(4), 0),
                    "events": 0,
                    "syncs": 0,
                    "resets": 0,
                }
                for key in ids
            }
            for step, (key, tid, op, code) in enumerate(trace, start=1):
                with self.subTest(
                    policy=policy, step=step, ctx=key, tid=tid, op=op, code=code
                ):
                    expected = reference_step(states[key], op, tid, code, policy, 73)
                    kwargs = {} if op == "reset_context" else {"thread_id": tid}
                    if code is not None:
                        kwargs["code"] = code
                    actual = getattr(contexts[key], op)(**kwargs)
                    self.assertIs(type(actual), type(expected))
                    self.assertEqual(actual, expected)

                    # Checking untouched contexts also catches cross-context writes.
                    for context_id, state in states.items():
                        errors = {t: v for t, v in state["slots"].items() if v != 0}
                        snapshot = contexts[context_id].snapshot()
                        self.assertEqual(
                            snapshot,
                            {
                                "context_id": context_id,
                                "trap_flag": state["flag"],
                                "trap_return_code": 73,
                                "sticky_policy": policy,
                                "thread_last_errors": errors,
                                "trap_event_count": state["events"],
                                "context_reset_count": state["resets"],
                                "sync_calls_count": state["syncs"],
                            },
                        )
                        self.assertEqual(
                            list(snapshot["thread_last_errors"]), sorted(errors)
                        )


class BoundaryAndStressTests(unittest.TestCase):
    def test_negative_first_code_survives_later_traps_and_sticky_sync(self):
        for first in (-1, -(1 << 31), -(1 << 32)):
            with self.subTest(first=first):
                ctx = TrapContextModel("negative", trap_return_code=46)
                self.assertIs(ctx.device_trap(first, thread_id=1), True)
                self.assertIs(ctx.device_trap(5, thread_id=2), False)
                self.assertEqual(ctx.sync(thread_id=2), 46)
                self.assertIs(ctx.device_trap(-9, thread_id=3), False)
                self.assertEqual(ctx.trap_flag, first)
                self.assertEqual(ctx.snapshot()["trap_flag"], first)
                self.assertEqual(ctx.get_last_error(1), 46)
                self.assertEqual(ctx.sync(thread_id=3), 46)
                self.assertEqual(ctx.trap_event_count, 3)

    def test_32_interleaved_thread_ids_preserve_first_code_and_each_slot(self):
        ctx = TrapContextModel("shared", trap_return_code=-63)
        # Alternate between the upper and lower halves so ID 16 writes first.
        order = [tid for low in range(16) for tid in (low + 16, low)]
        for tid in range(32):
            ctx.set_last_error(100 + tid, thread_id=tid)
        for index, tid in enumerate(order):
            won = ctx.device_trap(200 + tid, thread_id=tid)
            self.assertIs(won, index == 0)
            self.assertEqual(ctx.trap_flag, 216)
            self.assertEqual(ctx.peek_last_error(tid), -63)
        self.assertEqual(ctx.trap_event_count, 32)
        self.assertEqual(
            ctx.snapshot()["thread_last_errors"], dict.fromkeys(range(32), -63)
        )

        for tid in range(0, 32, 2):
            self.assertEqual(ctx.get_last_error(tid), -63)
        for tid in reversed(order):
            self.assertEqual(ctx.peek_last_error(tid), -63 if tid % 2 else 0)
            self.assertIs(ctx.device_trap(-100 - tid, thread_id=tid), False)
        self.assertEqual(ctx.trap_event_count, 64)
        self.assertEqual(ctx.trap_flag, 216)
        for tid in range(32):
            self.assertEqual(ctx.get_last_error(tid), -63)
        self.assertEqual(ctx.snapshot()["thread_last_errors"], {})
        self.assertEqual(ctx.sync(thread_id=31), -63)

    def test_only_sync_increments_sync_count_once_per_success_or_error(self):
        for policy in ("context_sticky", "clear_on_sync"):
            with self.subTest(policy=policy):
                ctx = TrapContextModel(0, trap_return_code=29, sticky_policy=policy)
                self.assertEqual(ctx.sync_calls_count, 0)
                self.assertEqual(ctx.sync(), 0)
                self.assertEqual(ctx.sync_calls_count, 1)
                self.assertTrue(ctx.device_trap(-8))
                self.assertEqual(ctx.sync_calls_count, 1)
                self.assertFalse(ctx.device_trap(9, thread_id=2))
                self.assertEqual(ctx.sync_calls_count, 1)
                self.assertEqual(ctx.sync(thread_id=1), 29)
                self.assertEqual(ctx.sync_calls_count, 2)
                expected = 29 if policy == "context_sticky" else 0
                self.assertEqual(ctx.sync(thread_id=2), expected)
                self.assertEqual(ctx.sync_calls_count, 3)
                ctx.reset_context()
                self.assertEqual(ctx.sync_calls_count, 3)
                self.assertEqual(ctx.sync(), 0)
                self.assertEqual(ctx.sync_calls_count, 4)
                self.assertEqual(ctx.snapshot()["sync_calls_count"], 4)

    def test_integer_and_same_spelling_string_have_independent_contexts(self):
        system = TrapSystem(trap_return_code=54)
        text = system.get_context("7")
        number = system.get_context(7)
        self.assertIsNot(number, text)
        self.assertEqual(system.context_ids(), [7, "7"])
        self.assertTrue(number.device_trap(-13, thread_id=5))
        self.assertEqual(text.peek_last_error(5), 0)
        self.assertEqual(system.sync_all(), {7: 54, "7": 0})
        self.assertTrue(text.device_trap(24, thread_id=5))
        self.assertEqual((number.trap_flag, text.trap_flag), (-13, 24))
        number.reset_context()
        self.assertEqual(system.sync_all(), {7: 0, "7": 54})
        self.assertEqual(text.get_last_error(5), 54)
        self.assertEqual(number.context_reset_count, 1)
        self.assertEqual(text.context_reset_count, 0)
        self.assertIs(system.get_context("7"), text)
        self.assertIs(system.get_context(7), number)

    def test_invalid_proxy_inputs_raise_value_error_without_side_effects(self):
        system = TrapSystem(trap_return_code=12, sticky_policy="clear_on_sync")
        ctx = system.get_context(1)
        ctx.device_trap(-6)
        before = ctx.snapshot()
        # A spec lets a mock pass isinstance checks without a real int/str value.
        for spec_type in (int, str):
            with self.subTest(context_id=spec_type):
                with self.assertRaises(ValueError):
                    system.get_context(Mock(spec=spec_type))
        with self.assertRaises(ValueError):
            ctx.sync(thread_id=Mock(spec=int))
        with self.assertRaises(ValueError):
            ctx.set_last_error(Mock(spec=int))
        with self.assertRaises(ValueError):
            TrapSystem(trap_return_code=12, sticky_policy=Mock(spec=str))
        self.assertEqual(ctx.snapshot(), before)
        self.assertEqual(system.context_ids(), [1])


if __name__ == "__main__":
    unittest.main()
