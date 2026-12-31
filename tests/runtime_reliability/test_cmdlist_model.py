"""Offline tests for Level Zero command list recording, replay and batch fences."""

import importlib.util
import json
import random
import sys
import unittest
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "python/cuda_a770/_cmdlist_model.py"
spec = importlib.util.spec_from_file_location("_l0_cmdlist_model_under_test", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class CommandListTests(unittest.TestCase):
    def setUp(self):
        self.cl = mod.CommandListModel(0)

    def record_three(self):
        for count, name in enumerate(("scale", "add"), start=1):
            result = self.cl.append_kernel(name, grid=(4, 2, 1), group=(8, 1, 1), args_count=2)
            self.assertEqual(result, {"ok": True, "reason": "appended", "command_count": count})
        self.assertEqual(
            self.cl.append_memcpy(128, "host", "device"),
            {"ok": True, "reason": "appended", "command_count": 3},
        )

    def test_record_close_and_first_submission(self):
        cl = self.cl
        self.assertEqual(cl.state, "open")
        self.assertIsNone(cl._last_ticket)
        self.assertEqual(cl.max_commands, 4096)
        self.record_three()
        self.assertEqual(len(cl.commands), 3)
        before = deepcopy(vars(cl))
        self.assertEqual(
            cl.execute(fence_ticket=1),
            {"ok": False, "reason": "execute_requires_closed_state", "state": "open"},
        )
        self.assertEqual(vars(cl), before)
        self.assertEqual(cl.close(), {"ok": True, "reason": "closed", "command_count": 3})
        self.assertEqual(cl.state, "closed")
        self.assertEqual(cl.close_count, 1)
        result = cl.execute(fence_ticket=1)
        self.assertTrue(result["ok"])
        self.assertEqual(result["reason"], "submitted")
        self.assertEqual(result["ticket"], 1)
        self.assertIs(result["is_replay"], False)
        self.assertEqual(result["command_count"], 3)
        self.assertEqual(cl.state, "in_flight")
        self.assertEqual(cl._last_ticket, 1)
        self.assertEqual(cl.submit_count, 1)
        self.assertEqual(cl.replay_count, 0)

    def test_in_flight_rejections_preserve_recording_and_fence(self):
        cl = self.cl
        self.record_three()
        cl.close()
        cl.execute(fence_ticket=1)
        before = deepcopy(vars(cl))

        def assert_rejected(result, reason):
            self.assertEqual(result, {"ok": False, "reason": reason, "state": "in_flight"})
            self.assertEqual(len(cl.commands), 3)
            self.assertEqual(cl.state, "in_flight")
            self.assertEqual(cl._last_ticket, 1)
            self.assertEqual(vars(cl), before)

        assert_rejected(
            cl.append_kernel("extra", grid=(1, 1, 1), group=(1, 1, 1), args_count=0),
            "append_requires_open_state",
        )
        assert_rejected(cl.append_memcpy(8, "b", "a"), "append_requires_open_state")
        assert_rejected(cl.close(), "command_list_in_flight")
        assert_rejected(cl.execute(fence_ticket=2), "command_list_in_flight")
        assert_rejected(cl.reset(), "command_list_in_flight")

    def test_only_matching_fence_allows_replay(self):
        cl = self.cl
        self.record_three()
        cl.close()
        cl.execute(fence_ticket=5)
        before = deepcopy(vars(cl))
        self.assertEqual(
            cl.complete_fence(999),
            {"ok": False, "reason": "fence_ticket_mismatch", "state": "in_flight"},
        )
        self.assertEqual(cl.state, "in_flight")
        self.assertEqual(vars(cl), before)
        self.assertEqual(
            cl.complete_fence(5), {"ok": True, "reason": "completed", "state": "closed"}
        )
        self.assertEqual(cl.state, "closed")
        replay = cl.execute(fence_ticket=6)
        self.assertTrue(replay["ok"])
        self.assertIs(replay["is_replay"], True)
        self.assertEqual(replay["command_count"], 3)
        self.assertEqual(cl.replay_count, 1)
        self.assertEqual(cl.submit_count, 2)
        self.assertEqual(cl.close_count, 1)
        self.assertEqual(cl.commands, before["commands"])
        self.assertEqual(cl.complete_fence(5)["reason"], "fence_ticket_mismatch")
        self.assertEqual(cl._last_ticket, 6)
        self.assertEqual(cl.state, "in_flight")

    def test_closed_recording_and_spurious_completions(self):
        cl = self.cl
        self.assertEqual(
            cl.complete_fence(0), {"ok": False, "reason": "not_in_flight", "state": "open"}
        )
        cl.append_memcpy(4, "b", "a")
        cl.close()
        before = deepcopy(vars(cl))
        self.assertEqual(cl.close(), {"ok": False, "reason": "already_closed", "state": "closed"})
        rejected = {"ok": False, "reason": "append_requires_open_state", "state": "closed"}
        self.assertEqual(cl.append_memcpy(4, "a", "b"), rejected)
        result = cl.append_kernel("k", grid=(1, 1, 1), group=(1, 1, 1), args_count=0)
        self.assertEqual(result, rejected)
        self.assertEqual(
            cl.complete_fence(0), {"ok": False, "reason": "not_in_flight", "state": "closed"}
        )
        self.assertEqual(vars(cl), before)

    def test_reset_retains_totals_and_starts_a_new_recording(self):
        cl = self.cl
        self.record_three()
        cl.close()
        cl.execute(fence_ticket=0)
        self.assertEqual(
            cl.reset(), {"ok": False, "reason": "command_list_in_flight", "state": "in_flight"}
        )
        cl.complete_fence(0)
        cl.execute(fence_ticket=1)
        cl.complete_fence(1)
        self.assertEqual(cl.reset(), {"ok": True, "reason": "reset_to_open", "command_count": 0})
        self.assertEqual(cl.commands, [])
        self.assertEqual(cl.state, "open")
        self.assertFalse(cl._executed_since_reset)
        self.assertEqual((cl.submit_count, cl.replay_count), (2, 1))
        self.assertEqual((cl.close_count, cl.reset_count), (1, 1))
        cl.append_memcpy(1, "new", "old")
        self.assertEqual(cl.commands[0]["index"], 0)
        cl.close()
        self.assertFalse(cl.execute(fence_ticket=2)["is_replay"])
        self.assertEqual((cl.submit_count, cl.replay_count), (3, 1))

    def test_reset_open_and_replay_empty_recording(self):
        cl = self.cl
        cl.append_memcpy(1, "b", "a")
        self.assertTrue(cl.reset()["ok"])
        self.assertEqual(cl.commands, [])
        self.assertEqual(cl.close(), {"ok": True, "reason": "closed", "command_count": 0})
        self.assertFalse(cl.execute(fence_ticket=0)["is_replay"])
        self.assertTrue(cl.complete_fence(0)["ok"])
        self.assertTrue(cl.execute(fence_ticket=1)["is_replay"])
        self.assertEqual(cl.commands, [])

    def test_capacity_and_copied_command_arguments(self):
        cl = mod.CommandListModel(7, max_commands=2)
        grid = [16, 2, 1]
        group = [8, 4, 1]
        self.assertTrue(cl.append_kernel("mul", grid=grid, group=group, args_count=0)["ok"])
        grid[0] = 100
        group.clear()
        self.assertEqual(cl.append_memcpy(32, "out", "in")["command_count"], 2)
        expected = [
            {
                "op": "kernel", "index": 0, "kernel": "mul", "grid": [16, 2, 1],
                "group": [8, 4, 1], "args_count": 0,
            },
            {"op": "memcpy", "index": 1, "bytes": 32, "dst": "out", "src": "in"},
        ]
        self.assertEqual(cl.commands, expected)
        full = {"ok": False, "reason": "command_list_capacity_exceeded", "state": "open"}
        self.assertEqual(cl.append_memcpy(1, "x", "y"), full)
        self.assertEqual(cl.commands, expected)
        self.assertEqual(
            cl.append_kernel("k", grid=(1, 1, 1), group=(1, 1, 1), args_count=1), full
        )
        self.assertEqual(cl.commands, expected)
        self.assertEqual(cl.state, "open")

    def test_invalid_construction_and_recording_fields(self):
        for list_id, limit in ((-1, 1), (True, 1), (0, 0), (0, False), (0, 1.5)):
            with self.subTest(list_id=list_id, limit=limit), self.assertRaises(ValueError):
                mod.CommandListModel(list_id, max_commands=limit)

        cl = self.cl
        valid = dict(kernel_name="k", grid=(2, 1, 1), group=(1, 1, 1), args_count=0)
        for field, bad_values in (
            ("kernel_name", ("", 1)),
            ("grid", ((0, 1, 1), (1, 2), [True, 1, 1], "123")),
            ("group", ((1, -1, 1), (1, 2, 3, 4), [1, 1.5, 1])),
            ("args_count", (-1, False, 1.0)),
        ):
            for value in bad_values:
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, field):
                        cl.append_kernel(**{**valid, field: value})
        for args in ((-1, "b", "a"), (0, "b", "a"), (True, "b", "a"), (8, "", "a"), (8, "b", 0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                cl.append_memcpy(*args)
        self.assertEqual(cl.commands, [])
        self.assertEqual(cl.state, "open")

    def test_invalid_tickets_cannot_submit_or_match_integer_tickets(self):
        cl = self.cl
        cl.close()
        for ticket in (True, False, -1, 1.0, "1"):
            with self.subTest(ticket=ticket), self.assertRaises(ValueError):
                cl.execute(fence_ticket=ticket)
        self.assertEqual(cl.state, "closed")
        self.assertEqual(cl.submit_count, 0)
        cl.execute(fence_ticket=1)
        with self.assertRaises(ValueError):
            cl.complete_fence(True)
        self.assertEqual(cl.state, "in_flight")
        self.assertTrue(cl.complete_fence(1)["ok"])

    def test_ten_replays_preserve_command_bytes(self):
        cl = self.cl
        self.record_three()

        def command_bytes():
            return json.dumps(cl.commands, separators=(",", ":")).encode("utf-8")

        original = command_bytes()
        self.assertTrue(cl.close()["ok"])
        self.assertIs(cl.execute(fence_ticket=0)["is_replay"], False)
        self.assertTrue(cl.complete_fence(0)["ok"])
        self.assertEqual(cl.replay_count, 0)
        self.assertEqual(command_bytes(), original)
        for ticket in range(1, 11):
            with self.subTest(replay=ticket):
                result = cl.execute(fence_ticket=ticket)
                self.assertTrue(result["ok"])
                self.assertIs(result["is_replay"], True)
                self.assertEqual(cl.replay_count, ticket)
                self.assertEqual(cl.submit_count, ticket + 1)
                self.assertEqual(command_bytes(), original)
                self.assertTrue(cl.complete_fence(ticket)["ok"])
                self.assertEqual(cl.state, "closed")
                self.assertEqual(cl.replay_count, ticket)
                self.assertEqual(command_bytes(), original)
        self.assertEqual(cl.close_count, 1)
        self.assertEqual(cl.reset_count, 0)

    def test_close_in_flight_cannot_release_recording(self):
        cl = self.cl
        self.record_three()
        cl.close()
        cl.execute(fence_ticket=41)
        before = deepcopy(vars(cl))
        blocked = {"ok": False, "reason": "command_list_in_flight", "state": "in_flight"}
        self.assertEqual(cl.close(), blocked)
        self.assertEqual(cl.state, "in_flight")
        self.assertEqual(cl.close_count, 1)
        self.assertEqual(cl.execute(fence_ticket=42), blocked)
        self.assertEqual(cl.reset(), blocked)
        self.assertEqual(vars(cl), before)
        self.assertTrue(cl.complete_fence(41)["ok"])
        self.assertEqual(cl.close(), {"ok": False, "reason": "already_closed", "state": "closed"})
        self.assertTrue(cl.execute(fence_ticket=42)["is_replay"])

    def test_seeded_1000_step_state_invariants(self):
        rng = random.Random(31038)
        cl = mod.CommandListModel(7, max_commands=3)
        actions = {
            "kernel": lambda n: cl.append_kernel(
                "scale", grid=(n + 1, 1, 1), group=(8, 1, 1), args_count=2
            ),
            "memcpy": lambda n: cl.append_memcpy(n + 1, "out", "in"),
            "close": lambda n: cl.close(),
            "execute": lambda n: cl.execute(fence_ticket=n),
            "complete": lambda n: cl.complete_fence(cl._last_ticket or 0),
            "mismatch": lambda n: cl.complete_fence(1000 + n),
            "reset": lambda n: cl.reset(),
        }
        transitions = {
            "open": {"kernel": "open", "memcpy": "open", "close": "closed", "reset": "open"},
            "closed": {"execute": "in_flight", "reset": "open"},
            "in_flight": {"complete": "closed"},
        }
        visited = set()
        for step in range(1000):
            op = rng.choice(tuple(actions))
            before = deepcopy(vars(cl))
            state = cl.state
            visited.add((state, op))
            target = transitions[state].get(op)
            append = op in ("kernel", "memcpy")
            if append and len(cl.commands) == cl.max_commands:
                target = None

            with self.subTest(step=step, state=state, op=op):
                result = actions[op](step)
                self.assertIs(result["ok"], target is not None)
                if target is None:
                    self.assertEqual(result["state"], state)
                    self.assertEqual(vars(cl), before)
                    continue

                self.assertEqual(cl.state, target)
                commands = before["commands"]
                if append:
                    self.assertEqual(cl.commands[:-1], commands)
                    self.assertEqual(cl.commands[-1]["index"], len(commands))
                    self.assertEqual(cl.commands[-1]["op"], op)
                    self.assertLessEqual(len(cl.commands), cl.max_commands)
                else:
                    self.assertEqual(cl.commands, [] if op == "reset" else commands)

                executed = before["_executed_since_reset"]
                submitted = op == "execute"
                if submitted:
                    self.assertIs(result["is_replay"], executed)
                    self.assertEqual(cl._last_ticket, step)
                else:
                    self.assertEqual(cl._last_ticket, before["_last_ticket"])
                self.assertIs(cl._executed_since_reset, op != "reset" and (executed or submitted))
                self.assertEqual(cl.close_count, before["close_count"] + (op == "close"))
                self.assertEqual(cl.reset_count, before["reset_count"] + (op == "reset"))
                self.assertEqual(cl.submit_count, before["submit_count"] + submitted)
                self.assertEqual(cl.replay_count, before["replay_count"] + (submitted and executed))

        self.assertEqual(visited, {(state, op) for state in transitions for op in actions})
        self.assertGreater(cl.replay_count, 0)


class CommandQueueTests(unittest.TestCase):
    def setUp(self):
        self.queue = mod.L0CommandQueueModel()
        self.lists = [mod.CommandListModel(i) for i in range(3)]
        for cl in self.lists:
            cl.append_memcpy(8, "b", "a")

    def test_atomic_preflight_then_shared_fence_and_idempotent_signal(self):
        queue = self.queue
        cl0, cl1, cl2 = self.lists
        cl0.close()
        cl1.close()
        before = deepcopy([vars(cl) for cl in self.lists])
        rejected = queue.submit_lists([cl0, cl1, cl2])
        self.assertFalse(rejected["ok"])
        self.assertEqual(rejected["reason"], "execute_requires_closed_state")
        self.assertEqual(cl0.state, "closed")
        self.assertEqual(cl1.state, "closed")
        self.assertEqual(cl2.state, "open")
        self.assertEqual([vars(cl) for cl in self.lists], before)
        self.assertEqual(queue.tickets, {})
        self.assertEqual(queue.ticket_counter, 1000)

        cl2.close()
        result = queue.submit_lists([cl0, cl1, cl2])
        self.assertEqual(
            result, {"ok": True, "ticket": 1000, "count": 3, "is_batch_replay": False}
        )
        ticket = result["ticket"]
        self.assertEqual(
            queue.tickets[ticket],
            {"list_ids": [0, 1, 2], "count": 3, "stream_ordinal": 0, "done": False},
        )
        for cl in self.lists:
            self.assertEqual(cl.state, "in_flight")
            self.assertEqual(cl._last_ticket, ticket)
            self.assertEqual(cl.submit_count, 1)
        self.assertEqual(queue.signal_ticket(ticket), {"ok": True, "completed_lists": 3})
        for cl in self.lists:
            self.assertEqual(cl.state, "closed")
        self.assertTrue(queue.tickets[ticket]["done"])
        self.assertEqual(
            queue.signal_ticket(ticket), {"ok": True, "already_done": True, "completed_lists": 0}
        )

    def test_empty_batch_and_unknown_ticket_do_not_allocate(self):
        queue = self.queue
        self.assertEqual(queue.submit_lists([]), {"ok": False, "reason": "empty_submission_batch"})
        self.assertEqual(queue.signal_ticket(999), {"ok": False, "reason": "unknown_ticket"})
        with self.assertRaises(ValueError):
            queue.signal_ticket(True)
        self.assertEqual(queue.tickets, {})
        self.assertEqual(queue.ticket_counter, 1000)

    def test_duplicate_invalid_and_in_flight_members_cannot_partially_submit(self):
        queue = self.queue
        cl0, cl1, cl2 = self.lists
        for cl in self.lists:
            cl.close()
        first = queue.submit_lists([cl2])
        before = deepcopy([vars(cl) for cl in self.lists])
        for last, reason in (
            (cl0, "duplicate_command_list_in_batch"),
            (cl2, "command_list_in_flight"),
        ):
            with self.subTest(reason=reason):
                result = queue.submit_lists([cl0, cl1, last])
                self.assertFalse(result["ok"])
                self.assertEqual(result["reason"], reason)
                self.assertEqual([vars(cl) for cl in self.lists], before)
        with self.assertRaises(TypeError):
            queue.submit_lists([cl0, cl1, None])
        self.assertEqual([vars(cl) for cl in self.lists], before)
        self.assertEqual(queue.ticket_counter, 1001)
        self.assertEqual(list(queue.tickets), [first["ticket"]])

    def test_disjoint_batches_and_replay_after_one_reset(self):
        queue = self.queue
        cl0, cl1, cl2 = self.lists
        for cl in self.lists:
            cl.close()
        first = queue.submit_lists(iter([cl1, cl0]))["ticket"]
        second = queue.submit_lists([cl2])["ticket"]
        self.assertEqual((first, second), (1000, 1001))
        self.assertEqual(queue.tickets[first]["list_ids"], [1, 0])
        self.assertEqual(queue.tickets[second]["stream_ordinal"], 1)
        self.assertEqual(queue.signal_ticket(first)["completed_lists"], 2)
        self.assertEqual(cl2.state, "in_flight")
        self.assertEqual(cl2._last_ticket, second)
        self.assertFalse(queue.tickets[second]["done"])
        self.assertEqual(queue.signal_ticket(second)["completed_lists"], 1)

        replay = queue.submit_lists(self.lists)
        self.assertTrue(replay["is_batch_replay"])
        self.assertTrue(queue.signal_ticket(first)["already_done"])
        self.assertEqual([cl.state for cl in self.lists], ["in_flight"] * 3)
        self.assertEqual(queue.signal_ticket(replay["ticket"])["completed_lists"], 3)
        cl1.reset()
        cl1.close()
        mixed = queue.submit_lists(self.lists)
        self.assertFalse(mixed["is_batch_replay"])
        self.assertEqual([cl.replay_count for cl in self.lists], [2, 1, 2])
        self.assertEqual([cl.submit_count for cl in self.lists], [3, 3, 3])
        self.assertEqual(queue.signal_ticket(mixed["ticket"])["completed_lists"], 3)

    def test_late_batch_signal_cannot_complete_a_new_submission(self):
        queue = self.queue
        cl0, cl1, _ = self.lists
        cl0.close()
        cl1.close()
        old = queue.submit_lists([cl0, cl1])["ticket"]
        self.assertTrue(cl0.complete_fence(old)["ok"])
        new = queue.submit_lists([cl0])["ticket"]
        self.assertEqual(queue.signal_ticket(old), {"ok": True, "completed_lists": 1})
        self.assertEqual(cl1.state, "closed")
        self.assertEqual(cl0.state, "in_flight")
        self.assertEqual(cl0._last_ticket, new)
        self.assertEqual(queue.signal_ticket(new)["completed_lists"], 1)
        self.assertEqual(cl0.state, "closed")

    def test_duplicate_command_list_in_batch_does_not_consume_ticket(self):
        queue = self.queue
        cl0 = self.lists[0]
        self.assertEqual(
            queue.submit_lists([cl0, cl0]),
            {"ok": False, "reason": "duplicate_command_list_in_batch", "state": "open"},
        )
        cl0.close()
        before = deepcopy(vars(cl0))
        self.assertEqual(
            queue.submit_lists([cl0, cl0]),
            {"ok": False, "reason": "duplicate_command_list_in_batch", "state": "closed"},
        )
        self.assertEqual(vars(cl0), before)
        self.assertEqual(cl0.submit_count, 0)
        self.assertIsNone(cl0._last_ticket)
        self.assertEqual(queue.tickets, {})
        self.assertEqual(queue.ticket_counter, 1000)
        retry = queue.submit_lists([cl0])
        self.assertEqual(retry["ticket"], 1000)
        self.assertFalse(retry["is_batch_replay"])
        self.assertEqual(
            queue.submit_lists([cl0, cl0]),
            {"ok": False, "reason": "duplicate_command_list_in_batch", "state": "in_flight"},
        )
        self.assertEqual(cl0.submit_count, 1)
        self.assertEqual(queue.ticket_counter, 1001)
        self.assertEqual(queue.signal_ticket(1000)["completed_lists"], 1)

    def test_independent_queues_isolate_equal_ticket_numbers(self):
        left = self.queue
        right = mod.L0CommandQueueModel()
        shared, left_only, right_only = self.lists
        for cl in self.lists:
            cl.close()
        first = left.submit_lists([shared, left_only])["ticket"]
        self.assertEqual(first, 1000)
        self.assertEqual(right.ticket_counter, 1000)
        self.assertEqual(right.tickets, {})
        self.assertEqual(right.signal_ticket(first), {"ok": False, "reason": "unknown_ticket"})

        # Retire one list directly and submit it to the other queue before
        # the first queue receives the signal for the rest of its batch.
        self.assertTrue(shared.complete_fence(first)["ok"])
        other = right.submit_lists([shared, right_only])["ticket"]
        self.assertEqual(other, first)
        self.assertEqual(left.tickets[first]["list_ids"], [0, 1])
        self.assertEqual(right.tickets[other]["list_ids"], [0, 2])
        right_before = deepcopy(right.tickets)
        self.assertEqual(left.signal_ticket(first), {"ok": True, "completed_lists": 1})
        self.assertEqual(left_only.state, "closed")
        self.assertEqual(shared.state, "in_flight")
        self.assertEqual(right_only.state, "in_flight")
        self.assertEqual(right.tickets, right_before)

        second = left.submit_lists([left_only])["ticket"]
        self.assertEqual(second, 1001)
        self.assertEqual(right.ticket_counter, 1001)
        self.assertEqual(right.signal_ticket(second)["reason"], "unknown_ticket")
        self.assertEqual(right.signal_ticket(other), {"ok": True, "completed_lists": 2})
        self.assertEqual(shared.state, "closed")
        self.assertEqual(right_only.state, "closed")
        self.assertEqual(left_only.state, "in_flight")
        self.assertFalse(left.tickets[second]["done"])
        self.assertEqual(left.signal_ticket(second)["completed_lists"], 1)


if __name__ == "__main__":
    unittest.main()
