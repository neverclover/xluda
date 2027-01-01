"""CPU-only contract and full-history replay tests for CompactingLedger."""

import hashlib
import unittest
from copy import deepcopy
from random import Random

from tools.idempotent_compaction_ledger import CompactingLedger


def add(key, delta):
    return {"type": "add", "key": key, "delta": delta}


class FullHistory:
    """Keep every accepted batch and replay from zero for each expected state."""

    def __init__(self):
        self.log = []
        self.min_queryable_seq = 0

    @property
    def max_seq(self):
        return len(self.log)

    def append(self, request_id, ops):
        self.log.append((request_id, deepcopy(ops)))

    def compact(self, keep_recent):
        first = self.max_seq + 1 - keep_recent
        if first > self.min_queryable_seq:
            self.min_queryable_seq = first

    def replay(self, seq):
        state = {}
        for _, batch in self.log[:seq]:
            for op in batch:
                key = op["key"]
                state.setdefault(key, 0)
                state[key] += op["delta"]
        return state

    def snapshot_at(self, seq):
        return {
            "seq": seq,
            "state": self.replay(seq),
            "min_queryable_seq": self.min_queryable_seq,
            "max_seq": self.max_seq,
        }


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.ledger = CompactingLedger()

    def fill(self, count):
        for seq in range(1, count + 1):
            self.ledger.apply(f"r{seq}", [add("sum", seq), add(f"k{seq % 3}", -1)])

    def assert_rejected(self, method, *args, message=None):
        before = deepcopy(vars(self.ledger))
        latest = self.ledger.max_seq
        with self.assertRaises(ValueError) as error:
            method(*args)
        if message is not None:
            self.assertEqual(str(error.exception), message)
        self.assertEqual(vars(self.ledger), before)
        self.assertEqual(self.ledger.max_seq, latest)

    def test_initial_state_and_sequence_zero(self):
        self.assertEqual(self.ledger.state, {})
        self.assertEqual(self.ledger.next_seq, 1)
        self.assertEqual(self.ledger.max_seq, 0)
        self.assertEqual(self.ledger.min_queryable_seq, 0)
        self.assertEqual(self.ledger.snapshot_at(0), {
            "seq": 0, "state": {}, "min_queryable_seq": 0, "max_seq": 0,
        })

    def test_accumulation_keeps_zero_keys(self):
        result = self.ledger.apply("a", [add("x", 7), add("x", -2), add("y", 0)])
        self.assertEqual(result, {
            "applied": True, "duplicate": False, "seq": 1,
            "request_id": "a", "current_max_seq": 1,
        })
        self.ledger.apply("b", [add("x", -5), add("z", -6)])
        self.assertEqual(self.ledger.state, {"x": 0, "y": 0, "z": -6})
        self.assertEqual(self.ledger.snapshot_at(1)["state"], {"x": 5, "y": 0})
        self.assertEqual(self.ledger.snapshot_at(0)["state"], {})

    def test_empty_batch_consumes_one_sequence(self):
        self.ledger.apply("a", [add("x", 5)])
        self.assertEqual(self.ledger.apply("empty", []), {
            "applied": True, "duplicate": False, "seq": 2,
            "request_id": "empty", "current_max_seq": 2,
        })
        self.assertEqual(self.ledger.state, {"x": 5})
        self.assertEqual(self.ledger.journal[2], {"request_id": "empty", "ops": []})
        self.assertTrue(self.ledger.apply("empty", [])["duplicate"])
        self.assertEqual(self.ledger.next_seq, 3)

    def test_three_retries_return_original_sequence_and_live_max(self):
        ops = [add("x", 5)]
        self.ledger.apply("once", ops)
        for latest in range(1, 4):
            if latest > 1:
                self.ledger.apply(str(latest), [add("other", 1)])
            before = deepcopy(vars(self.ledger))
            self.assertEqual(self.ledger.apply("once", ops), {
                "applied": False, "duplicate": True, "seq": 1,
                "request_id": "once", "current_max_seq": latest,
            })
            self.assertEqual(vars(self.ledger), before)
        self.assertEqual(self.ledger.state, {"x": 5, "other": 2})

    def test_canonical_digest_and_reordered_fields(self):
        self.ledger.apply("a", [add("\u96ea", -2)])
        canonical = rb'[{"delta":-2,"key":"\u96ea","type":"add"}]'
        expected = hashlib.sha256(canonical).hexdigest()
        self.assertEqual(self.ledger.processed_requests, {"a": (1, expected)})
        retry = [{"key": "\u96ea", "delta": -2, "type": "add"}]
        self.assertTrue(self.ledger.apply("a", retry)["duplicate"])
        self.assertEqual(self.ledger.state, {"\u96ea": -2})

    def test_changed_delta_or_batch_order_conflicts(self):
        ops = [add("x", 3), add("y", -1)]
        self.ledger.apply("a", ops)
        for changed in ([add("x", 4), ops[1]], ops[::-1]):
            self.assert_rejected(self.ledger.apply, "a", changed,
                                 message="idempotency payload conflict")

    def test_invalid_third_operation_rolls_back_entire_batch(self):
        self.fill(3)
        self.ledger.compact(2)
        ops = [add("sum", 100), add("new", -5), add("bad", True)]
        self.assert_rejected(self.ledger.apply, "batch", ops)
        self.assertEqual(self.ledger.apply("batch", ops[:2])["seq"], 4)
        self.assertEqual(self.ledger.state["sum"], 106)

    def test_invalid_request_id_or_batch_container(self):
        self.fill(2)
        for request_id in ("", None, 1, False, []):
            with self.subTest(request_id=request_id):
                self.assert_rejected(self.ledger.apply, request_id, [add("x", 1)])
        for ops in (None, {}, (), "add", (add("x", 1),)):
            with self.subTest(ops=ops):
                self.assert_rejected(self.ledger.apply, "bad", ops)

    def test_malformed_operations_are_atomic(self):
        self.fill(1)
        invalid = [
            None, [], {}, {"type": "add", "key": "x"}, {"type": "add", "delta": 1},
            {"key": "x", "delta": 1}, {"type": "remove", "key": "x", "delta": 1},
            add("", 1), add(2, 1), add(None, 1), add("x", True), add("x", False),
            add("x", 1.0), add("x", "1"), add("x", None), dict(add("x", 1), extra=object()),
        ]
        for op in invalid:
            with self.subTest(op=op):
                self.assert_rejected(self.ledger.apply, "bad", [add("sum", -9), op])

    def test_caller_mutation_cannot_change_journal_or_snapshots(self):
        ops = [dict(add("x", 3), extra=[1])]
        original = deepcopy(ops)
        self.ledger.apply("a", ops)
        ops[0]["delta"] = 99
        ops[0]["extra"].append(2)
        ops.clear()
        self.assertEqual(self.ledger.journal[1], {"request_id": "a", "ops": original})
        self.ledger.apply("b", [add("y", 0)])
        self.ledger.compact(1)
        snapshot = self.ledger.snapshot_at(2)
        snapshot["state"].clear()
        self.assertEqual(self.ledger.state, {"x": 3, "y": 0})
        self.assertEqual(self.ledger.checkpoints[1], {"x": 3})
        self.assertEqual(self.ledger.snapshot_at(2)["state"], self.ledger.state)

    def test_invalid_snapshot_sequences(self):
        self.fill(2)
        for seq in (-1, 3, True, False, 1.0, "1", None):
            with self.subTest(seq=seq):
                self.assert_rejected(self.ledger.snapshot_at, seq)

    def test_invalid_compaction_limits(self):
        for bad in (0, -1, True, False, 1.0, "1", None):
            with self.subTest(bad=bad):
                self.assert_rejected(self.ledger.compact, bad, 1)
                self.assert_rejected(self.ledger.compact, 1, bad)
        self.fill(5)
        self.assert_rejected(self.ledger.compact, 1, 0)

    def test_empty_compaction(self):
        before = deepcopy(vars(self.ledger))
        self.assertEqual(self.ledger.compact(1), {
            "compacted": False, "min_queryable_seq": 0, "max_seq": 0,
            "journal_entries_kept": 0, "checkpoints_kept": len(self.ledger.checkpoints),
        })
        self.assertEqual(vars(self.ledger), before)

    def test_twenty_transactions_keep_last_five(self):
        self.fill(20)
        saved = [deepcopy(self.ledger.snapshot_at(s)) for s in range(21)]
        self.assertEqual(self.ledger.compact(keep_recent=5), {
            "compacted": True, "min_queryable_seq": 16, "max_seq": 20,
            "journal_entries_kept": 5, "checkpoints_kept": 1,
        })
        self.assertEqual(self.ledger.min_queryable_seq, 16)
        self.assertEqual(self.ledger.checkpoints, {15: saved[15]["state"]})
        self.assertEqual(list(self.ledger.journal), list(range(16, 21)))
        for seq in range(16, 21):
            # The watermark describes the query time, even for a historical state.
            expected = dict(saved[seq], min_queryable_seq=16)
            self.assertEqual(self.ledger.snapshot_at(seq), expected)
        self.assert_rejected(self.ledger.snapshot_at, 15,
                             message="seq before compaction watermark")

    def test_evicted_request_still_deduplicates_and_conflicts(self):
        self.fill(20)
        processed = deepcopy(self.ledger.processed_requests)
        self.ledger.compact(5)
        self.assertFalse(1 in self.ledger.journal)
        self.assertEqual(self.ledger.processed_requests, processed)
        before = deepcopy(vars(self.ledger))
        self.assertEqual(self.ledger.apply("r1", [add("sum", 1), add("k1", -1)]), {
            "applied": False, "duplicate": True, "seq": 1,
            "request_id": "r1", "current_max_seq": 20,
        })
        self.assertEqual(vars(self.ledger), before)
        self.assertEqual(self.ledger.max_seq, 20)
        self.assert_rejected(self.ledger.apply, "r1", [add("sum", 2), add("k1", -1)],
                             message="idempotency payload conflict")

    def test_only_latest_remains_queryable(self):
        self.fill(6)
        self.ledger.compact(keep_recent=1, keep_checkpoints=1)
        self.assertEqual(self.ledger.min_queryable_seq, self.ledger.max_seq)
        self.assertEqual(list(self.ledger.journal), [6])
        self.assertEqual(self.ledger.snapshot_at(6)["state"], self.ledger.state)
        self.assert_rejected(self.ledger.snapshot_at, 0,
                             message="seq before compaction watermark")

    def test_large_window_includes_sequence_zero(self):
        self.fill(4)
        saved = [self.ledger.snapshot_at(s) for s in range(5)]
        self.ledger.compact(keep_recent=5)
        self.assertEqual(self.ledger.min_queryable_seq, 0)
        self.assertEqual([self.ledger.snapshot_at(s) for s in range(5)], saved)

    def assert_coverage(self, ref):
        first = ref.min_queryable_seq
        self.assertEqual(self.ledger.min_queryable_seq, first)
        self.assertEqual(self.ledger.max_seq, ref.max_seq)
        self.assertEqual(self.ledger.state, ref.replay(ref.max_seq))
        self.assertEqual(self.ledger.checkpoints, {first - 1: ref.replay(max(0, first - 1))})
        self.assertEqual(list(self.ledger.journal), list(range(max(1, first), ref.max_seq + 1)))
        self.assertEqual(len(self.ledger.processed_requests), ref.max_seq)

    def test_every_pair_of_small_windows_has_gap_free_replay(self):
        for first in range(1, 8):
            for second in range(1, 10):
                with self.subTest(first=first, second=second):
                    self.ledger = CompactingLedger()
                    ref = FullHistory()
                    for end, window in ((5, first), (5, first), (7, second), (7, 20)):
                        for seq in range(ref.max_seq + 1, end + 1):
                            ops = [] if seq == 4 else [add("x", seq), add(str(seq), 0)]
                            ref.append(str(seq), ops)
                            self.ledger.apply(str(seq), ops)
                        old_min = self.ledger.min_queryable_seq
                        ref.compact(window)
                        self.ledger.compact(window, keep_checkpoints=1)
                        self.assertGreaterEqual(self.ledger.min_queryable_seq, old_min)
                        self.assert_coverage(ref)
                        for s in range(ref.min_queryable_seq, end + 1):
                            self.assertEqual(self.ledger.snapshot_at(s), ref.snapshot_at(s))

    def test_randomized_800_steps_against_full_history(self):
        rng = Random(731)
        ref = FullHistory()
        for step in range(800):
            with self.subTest(step=step):
                if ref.log and rng.random() < 0.5:
                    seq = rng.randint(1, ref.max_seq)
                    request_id, original = ref.log[seq - 1]
                    ops = deepcopy(original)
                    if rng.random() < 0.5:
                        self.assertEqual(self.ledger.apply(request_id, ops), {
                            "applied": False, "duplicate": True, "seq": seq,
                            "request_id": request_id, "current_max_seq": ref.max_seq,
                        })
                    else:
                        if ops:
                            ops[0]["delta"] += 1
                        else:
                            ops.append(add("x", 1))
                        self.assert_rejected(self.ledger.apply, request_id, ops,
                                             message="idempotency payload conflict")
                elif rng.random() < 0.35:
                    window = rng.randint(1, 15)
                    ref.compact(window)
                    self.ledger.compact(window, rng.randint(1, 4))
                else:
                    request_id = f"new-{step}"
                    ops = [add(rng.choice("abcd"), rng.randint(-9, 9))
                           for _ in range(rng.randrange(5))]
                    ref.append(request_id, ops)
                    self.assertEqual(self.ledger.apply(request_id, ops), {
                        "applied": True, "duplicate": False, "seq": ref.max_seq,
                        "request_id": request_id, "current_max_seq": ref.max_seq,
                    })
                self.assert_coverage(ref)
                for _ in range(10):
                    seq = rng.randint(ref.min_queryable_seq, ref.max_seq)
                    self.assertEqual(self.ledger.snapshot_at(seq), ref.snapshot_at(seq))

    def test_boundary_snapshot_out_of_range_leaves_every_field_unchanged(self):
        for seq in (-1, self.ledger.max_seq + 1):
            self.assert_rejected(self.ledger.snapshot_at, seq)
        self.fill(160)
        self.ledger.compact(100, 3)
        self.ledger.apply("tail", [])
        latest = self.ledger.max_seq
        for seq in (-1, latest + 1, -10**30, 10**30):
            with self.subTest(seq=seq):
                self.assert_rejected(self.ledger.snapshot_at, seq)
        self.assertEqual(self.ledger.snapshot_at(latest)["state"], self.ledger.state)

    def test_boundary_invalid_windows_preserve_advanced_watermark(self):
        self.fill(120)
        self.ledger.compact(80, 2)
        self.ledger.apply("tail", [add("sum", -20)])
        self.assertEqual(self.ledger.min_queryable_seq, 41)
        for window in (0, -1, -100, True, False):
            with self.subTest(window=window):
                self.assert_rejected(self.ledger.compact, window, 3)
                self.assertEqual(self.ledger.min_queryable_seq, 41)

    def test_boundary_checkpoint_densities_match_full_history(self):
        ref = FullHistory()
        for s in range(1, 321):
            ops = [] if s % 11 == 0 else [add("sum", s - 160), add(str(s % 9), s % 5 - 2)]
            self.ledger.apply(str(s), ops)
            ref.append(str(s), ops)

        # Move the base across existing checkpoints, then vary density at a fixed base.
        for window in (400, 320, 257, 189):
            ref.compact(window)
            first = ref.min_queryable_seq
            snapshots = {s: ref.snapshot_at(s) for s in range(first, ref.max_seq + 1)}
            previous_count = 0
            for budget in (1, 2, 3, 5):
                with self.subTest(window=window, budget=budget):
                    result = self.ledger.compact(window, budget)
                    points = sorted(self.ledger.checkpoints)
                    self.assertEqual(result["checkpoints_kept"], len(points))
                    self.assertGreater(len(points), previous_count)
                    self.assertLessEqual(len(points), budget)
                    previous_count = len(points)
                    self.assertEqual(points[0], first - 1)
                    self.assertLessEqual(points[-1], ref.max_seq)
                    for left, right in zip(points, points[1:]):
                        self.assertGreater(right - left, 1)
                    for point in points:
                        self.assertEqual(self.ledger.checkpoints[point], ref.replay(max(0, point)))
                    for s, expected in snapshots.items():
                        self.assertEqual(self.ledger.snapshot_at(s), expected, f"seq={s}")

    def test_boundary_replay_reads_only_after_nearest_checkpoint(self):
        self.fill(20)
        saved = [self.ledger.snapshot_at(s)["state"] for s in range(21)]
        self.ledger.compact(16, 3)
        # Exercise irregular spacing and insertion order independently of placement.
        for point in (16, 9):
            self.ledger.checkpoints[point] = saved[point].copy()
        reads = []

        class TracedJournal(dict):
            def __getitem__(self, seq):
                reads.append(seq)
                return super().__getitem__(seq)

        self.ledger.journal = TracedJournal(self.ledger.journal)
        for seq, base in ((12, 9), (16, 16), (20, 16), (5, 4), (9, 9)):
            reads.clear()
            snapshot = self.ledger.snapshot_at(seq)
            self.assertEqual(snapshot["state"], saved[seq])
            self.assertEqual(reads, list(range(base + 1, seq + 1)))
            snapshot["state"].clear()
            self.assertEqual(self.ledger.checkpoints[base], saved[base])

    def test_boundary_oversized_budget_and_new_tail_after_compaction(self):
        self.fill(200)
        saved = [self.ledger.snapshot_at(s)["state"] for s in range(201)]
        result = self.ledger.compact(160, 10**30)
        self.assertGreater(result["checkpoints_kept"], 1)
        self.assertLessEqual(result["checkpoints_kept"], 161)
        self.ledger.apply("tail", [add("x", 0)])
        saved.append(dict(saved[-1], x=0))
        for s in range(41, 202):
            self.assertEqual(self.ledger.snapshot_at(s)["state"], saved[s])
        self.ledger.compact(1, 1)
        self.assertEqual(self.ledger.checkpoints, {200: saved[200]})
        self.assertEqual(self.ledger.snapshot_at(201)["state"], saved[201])

    def test_boundary_processed_count_tracks_unique_ids_across_compactions(self):
        requests = {}
        for cycle in range(40):
            for i in range(32):
                request_id = f"batch-{cycle}-{i}"
                ops = [] if i == 0 else [add("x", i - cycle)]
                requests[request_id] = ops
                self.assertTrue(self.ledger.apply(request_id, ops)["applied"])
            window = 1 + cycle % 7
            self.ledger.compact(window)
            self.assertEqual(len(self.ledger.journal), window)
            self.assertEqual(len(self.ledger.processed_requests), len(requests))
            self.assertEqual(self.ledger.processed_requests.keys(), requests.keys())
            self.assertTrue(self.ledger.apply("batch-0-1", requests["batch-0-1"])["duplicate"])
            self.assertEqual(len(self.ledger.processed_requests), len(requests))

        before = deepcopy(vars(self.ledger))
        for seq, (request_id, ops) in enumerate(requests.items(), 1):
            retry = self.ledger.apply(request_id, ops)
            self.assertTrue(retry["duplicate"])
            self.assertEqual(retry["seq"], seq)
        self.assertEqual(vars(self.ledger), before)


if __name__ == "__main__":
    unittest.main()
