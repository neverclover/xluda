"""CPU-only lifecycle and signature tests for the Level Zero replay model."""

from collections import Counter
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import random
from typing import NamedTuple
import unittest


MODULE_PATH = Path(__file__).resolve().parents[2] / "tools" / "l0_replay_sig_cache_model.py"
spec = importlib.util.spec_from_file_location("l0_replay_sig_cache_model", MODULE_PATH)
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)
ReplayCacheModel = model.ReplayCacheModel


class ReplayCacheTests(unittest.TestCase):
    def setUp(self):
        self.cache = ReplayCacheModel(max_graphs=2)

    def submit_ready(self, stream, struct, ptr):
        result = self.cache.submit(stream, struct, ptr)
        self.cache.complete(result["graph_id"])
        return result

    def test_default_capacity_and_empty_stats(self):
        cache = ReplayCacheModel()
        self.assertEqual(cache.cache_snapshot(), [])
        self.assertEqual(cache.stats(), {
            "records_total": 0, "hits_total": 0, "rebinds_total": 0,
            "evictions_total": 0, "closed_handles_count": 0, "open_slots": 0,
            "in_flight_total": 0, "pending_invalidate_count": 0,
        })
        for i in range(32):
            cache.submit(0, (i,), (100,))
        with self.assertRaisesRegex(RuntimeError, "^all cache slots in flight$"):
            cache.submit(0, (32,), (100,))
        for gid in range(1, 33):
            cache.complete(gid)
        self.assertEqual(cache.submit(0, (32,), (100,))["evicted_graph_id"], 1)
        cache.complete(33)

    def test_record_then_exact_hit(self):
        self.assertEqual(self.submit_ready(7, (7, 32, 1), (101, 102)), {
            "action": "record", "graph_id": 1, "evicted_graph_id": None,
        })
        self.assertEqual(self.cache.submit(7, (7, 32, 1), (101, 102)), {
            "action": "hit", "graph_id": 1, "evicted_graph_id": None,
        })
        self.assertEqual(self.cache.stats(), {
            "records_total": 1, "hits_total": 1, "rebinds_total": 0,
            "evictions_total": 0, "closed_handles_count": 0, "open_slots": 1,
            "in_flight_total": 1, "pending_invalidate_count": 0,
        })
        self.cache.complete(1)

    def test_rebind_updates_only_the_last_binding(self):
        self.submit_ready(0, (32,), (101, 102))
        self.assertEqual(self.submit_ready(0, (32,), (101, 103)), {
            "action": "rebind", "graph_id": 1, "evicted_graph_id": None,
        })
        self.assertEqual(self.cache.stats()["rebinds_total"], 1)
        self.assertEqual(self.submit_ready(0, (32,), (101, 103))["action"], "hit")
        self.assertEqual(self.submit_ready(0, (32,), (101, 102))["action"], "rebind")
        self.assertEqual(self.cache.stats()["records_total"], 1)
        self.assertEqual(self.cache.stats()["rebinds_total"], 2)
        self.assertEqual(self.cache.closed_graph_ids, [])

    def test_new_topology_records_and_old_topology_stays_cached(self):
        self.submit_ready(7, (7, 32, 1), (101,))
        self.assertEqual(self.submit_ready(7, (7, 40, 1), (101,)), {
            "action": "record", "graph_id": 2, "evicted_graph_id": None,
        })
        self.assertEqual(self.submit_ready(7, (7, 32, 1), (101,)), {
            "action": "hit", "graph_id": 1, "evicted_graph_id": None,
        })
        self.assertEqual(self.cache.stats()["records_total"], 2)

    def test_streams_isolate_slots_but_share_capacity(self):
        self.submit_ready(10, (1,), (101,))
        self.assertEqual(self.submit_ready(11, (1,), (101,))["graph_id"], 2)
        self.assertEqual(self.submit_ready(10, (1,), (102,))["action"], "rebind")
        self.assertEqual(self.submit_ready(11, (1,), (101,))["action"], "hit")
        self.assertEqual(self.submit_ready(12, (1,), (101,))["evicted_graph_id"], 1)
        self.assertEqual(self.cache.closed_graph_ids, [1])

    def test_slot_counts_and_state_follow_outstanding_references(self):
        for ptr in ((101,), (101,), (102,)):
            self.cache.submit(0, (1,), ptr)
        slot = self.cache._cache[0, (1,)]
        self.assertEqual((slot.records, slot.hits, slot.rebinds), (1, 1, 1))
        for count in (3, 2, 1):
            self.assertEqual((slot.state, slot.in_flight), ("in_flight", count))
            self.cache.complete(1)
        self.assertEqual((slot.state, slot.in_flight), ("ready", 0))

    def test_hit_and_rebind_both_refresh_recency(self):
        self.submit_ready(0, (1,), (101,))
        self.submit_ready(0, (2,), (102,))
        self.submit_ready(0, (1,), (101,))
        self.assertEqual(self.submit_ready(0, (3,), (103,))["evicted_graph_id"], 2)
        self.submit_ready(0, (1,), (104,))
        self.assertEqual(self.submit_ready(0, (4,), (105,))["evicted_graph_id"], 3)
        self.assertEqual(self.cache.closed_graph_ids, [2, 3])
        self.assertEqual(self.cache.stats()["evictions_total"], 2)

    def test_eviction_skips_busy_oldest_without_deferring_eviction(self):
        cache = ReplayCacheModel(3)
        for i in (1, 2, 3):
            cache.submit(0, (i,), (101,))
        cache.complete(3)
        cache.complete(2)
        self.assertEqual(cache.submit(0, (4,), (101,)), {
            "action": "record", "graph_id": 4, "evicted_graph_id": 2,
        })
        cache.complete(1)
        cache.complete(4)
        self.assertEqual(cache.closed_graph_ids, [2])
        self.assertEqual([s["graph_id"] for s in cache.cache_snapshot()], [4, 3, 1])
        self.assertEqual(cache.submit(0, (5,), (101,))["evicted_graph_id"], 1)
        cache.complete(5)
        self.assertEqual(cache.closed_graph_ids, [2, 1])

    def test_evicted_id_cannot_complete_a_new_recording(self):
        cache = ReplayCacheModel(1)
        cache.submit(0, (1,), (101,))
        cache.complete(1)
        self.assertEqual(cache.submit(0, (2,), (101,))["evicted_graph_id"], 1)
        cache.complete(2)
        self.assertEqual(cache.submit(0, (1,), (101,)), {
            "action": "record", "graph_id": 3, "evicted_graph_id": 2,
        })
        with self.assertRaises(ValueError):
            cache.complete(1)
        self.assertEqual(cache.stats()["in_flight_total"], 1)
        cache.complete(3)
        self.assertEqual(cache.closed_graph_ids, [1, 2])

    def test_full_busy_miss_is_atomic_and_does_not_consume_an_id(self):
        self.cache.submit(0, (1,), (101,))
        self.cache.submit(0, (2,), (102,))
        self.cache.invalidate_struct(0, (1,))
        before = self.cache.cache_snapshot(), self.cache.stats()
        with self.assertRaisesRegex(RuntimeError, "^all cache slots in flight$"):
            self.cache.submit(0, (3,), (103,))
        self.assertEqual((self.cache.cache_snapshot(), self.cache.stats()), before)
        self.assertEqual(self.cache.closed_graph_ids, [])
        self.assertEqual(self.cache.submit(0, (2,), (102,))["action"], "hit")
        self.assertEqual(self.cache.submit(0, (2,), (103,))["action"], "rebind")
        self.cache.complete(1)
        self.assertEqual(self.submit_ready(0, (3,), (103,)), {
            "action": "record", "graph_id": 3, "evicted_graph_id": None,
        })
        for _ in range(3):
            self.cache.complete(2)
        self.assertEqual(self.cache.closed_graph_ids, [1])

    def test_invalidate_ready_closes_once_and_allows_fresh_record(self):
        self.assertFalse(self.cache.invalidate_struct(7, (32,)))
        self.submit_ready(7, (32,), (101,))
        self.assertTrue(self.cache.invalidate_struct(7, (32,)))
        self.assertFalse(self.cache.invalidate_struct(7, (32,)))
        self.assertEqual(self.cache.cache_snapshot(), [])
        self.assertEqual(self.cache.closed_graph_ids, [1])
        self.assertEqual(self.cache.stats()["evictions_total"], 0)
        self.assertEqual(self.submit_ready(7, (32,), (101,)), {
            "action": "record", "graph_id": 2, "evicted_graph_id": None,
        })

    def test_invalidate_waits_for_last_completion_then_reclaims_slot(self):
        for ptr in ((101,), (102,), (102,)):
            self.cache.submit(7, (32,), ptr)
        self.assertTrue(self.cache.invalidate_struct(7, (32,)))
        self.assertIs(self.cache.invalidate_struct(7, (32,)), False)
        for remaining in (3, 2, 1):
            self.assertEqual(self.cache.closed_graph_ids, [])
            self.assertEqual(self.cache.stats()["pending_invalidate_count"], 1)
            self.assertEqual(self.cache.cache_snapshot()[0]["in_flight"], remaining)
            self.cache.complete(1)
        self.assertEqual(self.cache.closed_graph_ids, [1])
        self.assertEqual(self.cache.cache_snapshot(), [])
        self.assertEqual(self.cache.stats(), {
            "records_total": 1, "hits_total": 1, "rebinds_total": 1,
            "evictions_total": 0, "closed_handles_count": 1, "open_slots": 0,
            "in_flight_total": 0, "pending_invalidate_count": 0,
        })
        with self.assertRaises(ValueError):
            self.cache.complete(1)
        self.assertEqual(self.cache.closed_graph_ids, [1])
        # A fresh recording of the same key can be invalidated independently.
        self.assertEqual(self.cache.submit(7, (32,), (101,))["graph_id"], 2)
        self.assertTrue(self.cache.invalidate_struct(7, (32,)))
        self.cache.complete(2)
        self.assertEqual(self.cache.closed_graph_ids, [1, 2])

    def test_pending_invalidation_survives_resubmit_and_is_stream_local(self):
        self.cache.submit(7, (32,), (101,))
        self.cache.submit(8, (32,), (101,))
        self.assertEqual(self.cache.submit(7, (32,), (102,))["action"], "rebind")
        self.assertTrue(self.cache.invalidate_struct(7, (32,)))
        with self.assertRaisesRegex(ValueError, "^slot pending invalidate$"):
            self.cache.submit(7, (32,), (101,))
        self.cache.complete(1)
        self.cache.complete(2)
        self.assertEqual(self.cache.closed_graph_ids, [])
        self.cache.complete(1)
        self.assertEqual(self.cache.closed_graph_ids, [1])
        self.assertEqual(self.submit_ready(8, (32,), (101,))["action"], "hit")
        self.assertEqual(self.cache.stats()["pending_invalidate_count"], 0)

    def test_fixed_vs_ping_pong_output(self):
        for outputs, action, hits, rebinds in (
            ((102,) * 20, "hit", 19, 0),
            ((102, 103) * 10, "rebind", 0, 19),
        ):
            with self.subTest(action=action):
                cache = ReplayCacheModel()
                for i, output in enumerate(outputs):
                    result = cache.submit(7, (7, 32, 1), (101, output, 104))
                    self.assertEqual(result, {
                        "action": action if i else "record",
                        "graph_id": 1, "evicted_graph_id": None,
                    })
                    cache.complete(1)
                self.assertEqual(cache.stats()["records_total"], 1)
                self.assertEqual(cache.stats()["hits_total"], hits)
                self.assertEqual(cache.stats()["rebinds_total"], rebinds)
                self.assertEqual(cache.closed_graph_ids, [])

    def test_snapshot_is_a_detached_json_value_in_mru_order(self):
        self.cache.submit(0, (1, 2), (101, 102))
        self.submit_ready(-1, (3,), (103,))
        expected = [
            {"stream_key": -1, "struct_sig": [3], "graph_id": 2,
             "in_flight": 0, "ptr_sig": [103]},
            {"stream_key": 0, "struct_sig": [1, 2], "graph_id": 1,
             "in_flight": 1, "ptr_sig": [101, 102]},
        ]
        snapshot = self.cache.cache_snapshot()
        self.assertEqual(snapshot, expected)
        self.assertEqual(json.loads(json.dumps(snapshot)), expected)
        snapshot[0]["struct_sig"].clear()
        snapshot[1]["ptr_sig"][0] = 500
        snapshot.pop()
        self.assertEqual(self.cache.cache_snapshot(), expected)
        self.cache.complete(1)

    def test_invalid_capacity(self):
        for value in (True, False, 0, -1, 2.0, "2", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ReplayCacheModel(value)

    def test_invalid_stream_and_signatures_cannot_disturb_full_cache(self):
        self.submit_ready(1, (1,), (101,))
        self.submit_ready(2, (2,), (102,))
        before = self.cache.cache_snapshot(), self.cache.stats()
        for stream in (True, False, 1.0, "1", None):
            with self.subTest(stream=stream):
                with self.assertRaises(ValueError):
                    self.cache.submit(stream, (1,), (101,))
                with self.assertRaises(ValueError):
                    self.cache.invalidate_struct(stream, (1,))
        for sig in ((), [1], 1, None, ([],), (({},),)):
            with self.subTest(sig=sig):
                with self.assertRaises(ValueError):
                    self.cache.submit(3, sig, (101,))
                with self.assertRaises(ValueError):
                    self.cache.submit(3, (3,), sig)
                with self.assertRaises(ValueError):
                    self.cache.invalidate_struct(1, sig)
        self.assertEqual((self.cache.cache_snapshot(), self.cache.stats()), before)
        self.assertEqual(self.cache.closed_graph_ids, [])

    def test_invalid_unknown_and_duplicate_completion(self):
        self.cache.submit(7, (1,), (101,))
        for gid in (True, 1.0, None, "1", -1, 0, 2):
            with self.subTest(gid=gid), self.assertRaises(ValueError):
                self.cache.complete(gid)
        self.assertEqual(self.cache.stats()["in_flight_total"], 1)
        self.cache.complete(1)
        with self.assertRaises(ValueError):
            self.cache.complete(1)
        self.assertEqual(self.cache.stats()["in_flight_total"], 0)


class ReplayCacheBoundaryTests(unittest.TestCase):
    def test_pending_rejects_hit_and_rebind_without_side_effects(self):
        cache = ReplayCacheModel(2)
        cache.submit(7, (32,), (101,))
        cache.submit(7, (32,), (101,))
        cache.submit(8, (32,), (201,))
        self.assertIs(cache.invalidate_struct(7, (32,)), True)

        # The pending slot is LRU. Check both a fully busy cache and a ready peer.
        for remaining in (2, 1):
            before = cache.cache_snapshot(), cache.stats()
            self.assertEqual(before[0][-1]["in_flight"], remaining)
            for ptr in ((101,), (102,)):
                with self.assertRaisesRegex(ValueError, "^slot pending invalidate$"):
                    cache.submit(7, (32,), ptr)
                self.assertEqual((cache.cache_snapshot(), cache.stats()), before)
                self.assertEqual(cache.pending_invalidate, {1})
                self.assertEqual(cache.closed_graph_ids, [])
            cache.complete(1)
            if remaining == 2:
                cache.complete(2)

        self.assertEqual(cache.closed_graph_ids, [1])
        self.assertEqual(cache.submit(7, (32,), (102,)), {
            "action": "record", "graph_id": 3, "evicted_graph_id": None,
        })
        with self.assertRaises(ValueError):
            cache.complete(1)
        cache.complete(3)

    def test_interleaved_streams_keep_bindings_and_pending_handles_separate(self):
        cache = ReplayCacheModel(3)
        for stream in (10, 20, 30):
            cache.submit(stream, (32,), (101,))
        self.assertTrue(cache.invalidate_struct(10, (32,)))
        self.assertTrue(cache.invalidate_struct(30, (32,)))
        self.assertEqual(cache.submit(20, (32,), (102,)), {
            "action": "rebind", "graph_id": 2, "evicted_graph_id": None,
        })
        cache.complete(3)
        self.assertEqual(cache.pending_invalidate, {1})
        self.assertEqual(cache.submit(30, (32,), (101,)), {
            "action": "record", "graph_id": 4, "evicted_graph_id": None,
        })
        cache.complete(1)
        self.assertEqual(cache.closed_graph_ids, [3, 1])
        self.assertEqual(cache.cache_snapshot(), [
            {"stream_key": 30, "struct_sig": [32], "graph_id": 4,
             "in_flight": 1, "ptr_sig": [101]},
            {"stream_key": 20, "struct_sig": [32], "graph_id": 2,
             "in_flight": 2, "ptr_sig": [102]},
        ])
        self.assertEqual(cache.submit(20, (32,), (102,))["action"], "hit")
        for gid in (2, 4, 2, 2):
            cache.complete(gid)
        self.assertEqual(cache.stats()["in_flight_total"], 0)
        self.assertEqual(cache.stats()["pending_invalidate_count"], 0)

    def test_pending_does_not_block_another_topology_on_the_same_stream(self):
        cache = ReplayCacheModel(2)
        cache.submit(7, (32,), (101,))
        cache.invalidate_struct(7, (32,))
        cache.submit(7, (40,), (101,))
        cache.complete(2)
        self.assertEqual(cache.submit(7, (48,), (101,)), {
            "action": "record", "graph_id": 3, "evicted_graph_id": 2,
        })
        self.assertEqual(cache.closed_graph_ids, [2])
        self.assertEqual(cache.pending_invalidate, {1})
        cache.complete(1)
        cache.complete(3)
        self.assertEqual(cache.closed_graph_ids, [2, 1])
        self.assertEqual(cache.stats()["evictions_total"], 1)

    def test_stats_and_snapshot_copies_are_independent_in_both_directions(self):
        cache = ReplayCacheModel(2)
        for stream in (7, 8):
            cache.submit(stream, (32, 1), (101, 102))
        cache.invalidate_struct(7, (32, 1))
        stats, slots = cache.stats(), cache.cache_snapshot()
        expected = deepcopy((stats, slots))
        saved = cache.stats(), cache.cache_snapshot()
        stats.clear()
        slots[0]["struct_sig"][0] = 99
        slots[1]["ptr_sig"].clear()
        slots[1]["in_flight"] = 0
        slots.reverse()
        self.assertEqual((cache.stats(), cache.cache_snapshot()), expected)
        self.assertEqual(saved, expected)

        cache.complete(1)
        cache.submit(8, (32, 1), (101, 103))
        cache.complete(2)
        cache.complete(2)
        self.assertEqual(saved, expected)
        self.assertEqual(cache.closed_graph_ids, [1])
        self.assertEqual(cache.cache_snapshot()[0]["ptr_sig"], [101, 103])

    def test_repeated_invalidation_is_a_noop_before_and_after_close(self):
        cache = ReplayCacheModel(1)
        cache.submit(7, (32,), (101,))
        cache.submit(7, (32,), (102,))
        self.assertIs(cache.invalidate_struct(7, (32,)), True)
        for _ in range(2):
            before = cache.cache_snapshot(), cache.stats()
            self.assertIs(cache.invalidate_struct(7, (32,)), False)
            self.assertEqual((cache.cache_snapshot(), cache.stats()), before)
            self.assertEqual(cache.closed_graph_ids, [])
            cache.complete(1)
        self.assertIs(cache.invalidate_struct(7, (32,)), False)
        self.assertEqual(cache.closed_graph_ids, [1])
        cache.submit(7, (32,), (101,))
        cache.complete(2)
        self.assertIs(cache.invalidate_struct(7, (32,)), True)
        self.assertIs(cache.invalidate_struct(7, (32,)), False)
        self.assertEqual(cache.closed_graph_ids, [1, 2])
        self.assertEqual(cache.stats()["closed_handles_count"], 2)

    def test_full_pending_cache_drains_in_reverse_order_under_load(self):
        streams, depth = 64, 32
        cache = ReplayCacheModel(streams)
        for stream in range(streams):
            for _ in range(depth):
                cache.submit(stream, (32,), (101, 102))
            self.assertTrue(cache.invalidate_struct(stream, (32,)))
        self.assertEqual(cache.stats()["in_flight_total"], streams * depth)
        with self.assertRaisesRegex(RuntimeError, "^all cache slots in flight$"):
            cache.submit(streams, (32,), (101, 102))
        for _ in range(depth - 1):
            for gid in range(1, streams + 1):
                cache.complete(gid)
        self.assertEqual(cache.closed_graph_ids, [])
        self.assertEqual(cache.stats()["pending_invalidate_count"], streams)
        for gid in range(streams, 0, -1):
            cache.complete(gid)
            self.assertEqual(cache.stats()["open_slots"], gid - 1)
        self.assertEqual(cache.closed_graph_ids, list(range(streams, 0, -1)))
        self.assertEqual(cache.cache_snapshot(), [])
        self.assertEqual(cache.stats(), {
            "records_total": streams, "hits_total": streams * (depth - 1),
            "rebinds_total": 0, "evictions_total": 0, "closed_handles_count": streams,
            "open_slots": 0, "in_flight_total": 0, "pending_invalidate_count": 0,
        })


class _LastSubmission(NamedTuple):
    step: int
    stream: int
    struct: tuple
    ptr: tuple


class RandomTraceTests(unittest.TestCase):
    def test_seeded_5000_step_reference_replay(self):
        # The oracle scans by graph ID, compares timestamps for recency and
        # stores one ticket per outstanding submit, including duplicate IDs.
        rng = random.Random(1234)
        capacity = 4
        cache = ReplayCacheModel(capacity)
        live = {}
        tickets = []
        pending = set()
        closed = []
        counts = Counter()

        def close(gid):
            del live[gid]
            pending.discard(gid)
            closed.append(gid)

        for step in range(5000):
            roll = rng.random()
            stream = rng.randrange(3)
            struct = (rng.randrange(4), 32)
            ptr = (101, rng.randrange(102, 105))
            gid = next((i for i, s in live.items()
                        if s.stream == stream and s.struct == struct), None)
            if roll < 0.50:
                ready = [i for i in live if i not in tickets]
                if gid in pending:
                    with self.assertRaisesRegex(ValueError, "^slot pending invalidate$"):
                        cache.submit(stream, struct, ptr)
                    counts["pending_reject"] += 1
                elif gid is None and len(live) == capacity and not ready:
                    with self.assertRaisesRegex(RuntimeError, "^all cache slots in flight$"):
                        cache.submit(stream, struct, ptr)
                    counts["blocked"] += 1
                else:
                    victim = None
                    if gid is None:
                        if len(live) == capacity:
                            victim = min(ready, key=lambda i: live[i].step)
                            close(victim)
                            counts["evict"] += 1
                        gid = counts["record"] + 1
                        action = "record"
                    else:
                        action = "hit" if live[gid].ptr == ptr else "rebind"
                    counts[action] += 1
                    tickets.append(gid)
                    live[gid] = _LastSubmission(step, stream, struct, ptr)
                    self.assertEqual(cache.submit(stream, struct, ptr), {
                        "action": action, "graph_id": gid, "evicted_graph_id": victim,
                    }, step)
            elif roll < 0.86 and tickets:
                gid = tickets.pop(rng.randrange(len(tickets)))
                cache.complete(gid)
                counts["complete"] += 1
                if gid in pending and gid not in tickets:
                    close(gid)
                    counts["deferred_close"] += 1
            elif gid in pending:
                self.assertIs(cache.invalidate_struct(stream, struct), False, step)
                counts["repeat_invalidate"] += 1
            else:
                self.assertIs(cache.invalidate_struct(stream, struct), gid is not None, step)
                if gid in tickets:
                    pending.add(gid)
                elif gid is not None:
                    close(gid)
                    counts["immediate_close"] += 1

            expected = [
                {"stream_key": s.stream, "struct_sig": list(s.struct), "graph_id": i,
                 "in_flight": tickets.count(i), "ptr_sig": list(s.ptr)}
                for i, s in sorted(live.items(), key=lambda pair: -pair[1].step)
            ]
            self.assertEqual(cache.cache_snapshot(), expected, step)
            self.assertEqual(cache.closed_graph_ids, closed, step)
            self.assertEqual(cache.pending_invalidate, pending, step)
            self.assertEqual(cache.stats(), {
                "records_total": counts["record"], "hits_total": counts["hit"],
                "rebinds_total": counts["rebind"], "evictions_total": counts["evict"],
                "closed_handles_count": len(closed), "open_slots": len(live),
                "in_flight_total": len(tickets), "pending_invalidate_count": len(pending),
            }, step)

        for event in ("record", "hit", "rebind", "evict", "blocked", "complete",
                      "deferred_close", "immediate_close", "pending_reject", "repeat_invalidate"):
            self.assertGreater(counts[event], 0, event)
        for gid in tickets:
            cache.complete(gid)
        for slot in live.values():
            cache.invalidate_struct(slot.stream, slot.struct)
        self.assertEqual(cache.cache_snapshot(), [])
        self.assertEqual(cache.stats()["pending_invalidate_count"], 0)
        self.assertEqual(sorted(cache.closed_graph_ids), list(range(1, counts["record"] + 1)))


if __name__ == "__main__":
    unittest.main()
