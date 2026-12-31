"""CPU-only tests for the stream-ordered memory pool reference model."""

import importlib.util
import random
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/mempool_policy_model.py"
spec = importlib.util.spec_from_file_location(
    "_runtime_reliability_mempool_policy", TARGET
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class TestStreamPoolModel(unittest.TestCase):
    def setUp(self):
        self.pool = mod.StreamPoolModel()

    def test_same_stream_immediate_reuse_requires_exact_size(self):
        pool = self.pool
        first = pool.malloc(1024, "s0")
        self.assertEqual(
            first, {"block_id": 1, "reused": False, "size": 1024, "stream": "s0"}
        )
        self.assertEqual(pool.free(1, "s0"), {"ok": True, "reason": "freed"})
        again = pool.malloc(1024, "s0")
        self.assertTrue(again["reused"])
        self.assertEqual(again["block_id"], first["block_id"])
        self.assertEqual(pool.clock, {"s0": 3})

        pool.free(1, "s0")
        larger = pool.malloc(2048, "s0")
        self.assertFalse(larger["reused"])
        self.assertEqual(larger["block_id"], 2)
        self.assertFalse(pool.malloc(512, "s0")["reused"])
        self.assertIn(1, pool.free_pool)

    def test_unsynchronized_stream_leaves_free_block_untouched(self):
        pool = self.pool
        original = pool.malloc(1024, "s0")["block_id"]
        pool.free(original, "s0")
        other = pool.malloc(1024, "s1")
        self.assertFalse(other["reused"])
        self.assertNotEqual(other["block_id"], original)
        self.assertIn(original, pool.free_pool)
        self.assertEqual(pool.stats()["free_bytes"], 1024)
        self.assertEqual(pool.known["s1"], {"s1": 1})

    def test_event_after_free_allows_cross_stream_reuse(self):
        pool = self.pool
        original = pool.malloc(1024, "s0")["block_id"]
        pool.free(original, "s0")
        self.assertIsNone(pool.record_event(1, "s0"))
        self.assertEqual(pool.free_pool[original]["release_vector"], {"s0": 2})
        self.assertEqual(pool.events[1], {"s0": 3})
        self.assertEqual(
            pool.wait_event("s1", 1), {"ok": True, "reason": "event_waited"}
        )
        reused = pool.malloc(1024, "s1")
        self.assertTrue(reused["reused"])
        self.assertEqual(reused["block_id"], original)
        self.assertEqual(pool.live_blocks[original]["alloc_stream"], "s1")
        self.assertNotIn(original, pool.free_pool)

    def test_smallest_safe_id_wins_regardless_of_free_order(self):
        pool = self.pool
        for stream in ("s0", "s1", "s1"):
            pool.malloc(128, stream)
        pool.free(3, "s1")
        pool.free(2, "s1")
        pool.free(1, "s0")
        self.assertEqual(pool.malloc(128, "s1")["block_id"], 2)
        self.assertEqual(set(pool.free_pool), {1, 3})
        pool.record_event(0, "s0")
        pool.wait_event("s1", 0)
        self.assertEqual(pool.malloc(128, "s1")["block_id"], 1)
        self.assertEqual(set(pool.free_pool), {3})

    def test_event_before_free_cannot_authorize_later_reuse(self):
        pool = self.pool
        bid = pool.malloc(1024, "s0")["block_id"]
        pool.record_event(1, "s0")
        pool.free(bid, "s0")
        pool.wait_event("s1", 1)
        self.assertEqual(pool.events[1], {"s0": 2})
        self.assertEqual(pool.known["s1"]["s0"], 2)
        self.assertEqual(pool.free_pool[bid]["release_vector"], {"s0": 3})
        self.assertFalse(pool.malloc(1024, "s1")["reused"])
        self.assertIn(bid, pool.free_pool)

    def test_transitive_wait_only_propagates_dependencies_at_record_time(self):
        pool = self.pool
        bid = pool.malloc(1024, "s0")["block_id"]
        pool.free(bid, "s0")
        pool.record_event(0, "s0")
        pool.record_event(1, "s1")
        pool.wait_event("s1", 0)
        pool.record_event(2, "s1")
        self.assertEqual(pool.events[1], {"s1": 1})
        self.assertEqual(pool.events[2], {"s0": 3, "s1": 3})

        pool.wait_event("s2", 1)
        self.assertFalse(pool.malloc(1024, "s2")["reused"])
        pool.wait_event("s2", 2)
        self.assertEqual(pool.known["s2"], {"s0": 3, "s1": 3, "s2": 3})
        result = pool.malloc(1024, "s2")
        self.assertTrue(result["reused"])
        self.assertEqual(result["block_id"], bid)

    def test_rerecord_does_not_advance_an_earlier_waiter(self):
        pool = self.pool
        bid = pool.malloc(1024, "s0")["block_id"]
        pool.free(bid, "s0")
        pool.record_event(7, "s0")
        pool.wait_event("s1", 7)
        self.assertEqual(pool.malloc(1024, "s0")["block_id"], bid)
        pool.free(bid, "s0")
        pool.record_event(7, "s0")
        self.assertEqual(pool.events[7], {"s0": 6})
        self.assertEqual(pool.known["s1"]["s0"], 3)
        self.assertFalse(pool.malloc(1024, "s1")["reused"])
        pool.wait_event("s2", 7)
        self.assertEqual(pool.known["s2"]["s0"], 6)
        self.assertEqual(pool.malloc(1024, "s2")["block_id"], bid)

    def test_rerecord_on_another_stream_replaces_the_snapshot(self):
        pool = self.pool
        bid = pool.malloc(1024, "s0")["block_id"]
        pool.free(bid, "s0")
        pool.record_event(1, "s0")
        pool.wait_event("early", 1)
        pool.record_event(1, "s1")
        pool.wait_event("late", 1)
        self.assertEqual(pool.events[1], {"s1": 1})
        self.assertNotIn("s0", pool.known["late"])
        self.assertFalse(pool.malloc(1024, "late")["reused"])
        self.assertEqual(pool.malloc(1024, "early")["block_id"], bid)

    def test_repeated_and_older_waits_preserve_newer_components(self):
        pool = self.pool
        pool.record_event(0, "s0")
        pool.record_event(1, "s0")
        pool.wait_event("s1", 1)
        pool.wait_event("s1", 1)
        pool.wait_event("s1", 0)
        self.assertEqual(pool.known["s1"], {"s0": 2, "s1": 3})
        pool.record_event(2, "s1")
        pool.wait_event("s0", 2)
        self.assertEqual(pool.known["s0"], {"s0": 3, "s1": 4})
        self.assertEqual(pool.known["s0"]["s0"], pool.clock["s0"])

    def test_reuse_depends_on_freeing_stream_even_if_allocated_elsewhere(self):
        pool = self.pool
        bid = pool.malloc(64, 0)["block_id"]
        pool.record_event(0, 0)
        pool.wait_event(1, 0)
        pool.free(bid, 1)
        self.assertEqual(pool.free_pool[bid]["last_free_stream"], 1)
        self.assertEqual(pool.free_pool[bid]["release_vector"], {0: 2, 1: 2})
        self.assertFalse(pool.malloc(64, 0)["reused"])
        self.assertEqual(pool.malloc(64, 1)["block_id"], bid)

    def test_threshold_retains_4096_then_trims_8192_and_drops_to_zero(self):
        pool = mod.StreamPoolModel(release_threshold=4096)
        for size in (1024, 1024, 2048, 4096):
            pool.malloc(size, "s0")
        for bid in (3, 2, 1):
            pool.free(bid, "s0")
        retained = pool.trim()
        self.assertEqual(retained["released_bytes"], 0)
        self.assertEqual(retained["released_block_ids"], [])
        self.assertEqual(retained["remaining_free_bytes"], 4096)
        self.assertEqual(retained["remaining_free_blocks"], 3)

        pool.free(4, "s0")
        self.assertEqual(pool.stats()["free_bytes"], 8192)
        trimmed = pool.trim()
        self.assertEqual(trimmed["released_bytes"], 4096)
        self.assertEqual(trimmed["released_block_ids"], [1, 2, 3])
        self.assertEqual(trimmed["remaining_free_bytes"], 4096)
        self.assertEqual(trimmed["remaining_free_blocks"], 1)
        self.assertEqual(trimmed["release_threshold"], 4096)

        dropped = pool.set_release_threshold(0, on_stream_for_trim="s1")
        self.assertEqual(dropped["released_block_ids"], [4])
        self.assertEqual(dropped["released_bytes"], 4096)
        self.assertEqual(dropped["release_threshold"], 0)
        self.assertEqual(pool.stats()["free_blocks"], 0)
        self.assertEqual(pool.stats()["free_bytes"], 0)
        self.assertNotIn("s1", pool.clock)

    def test_explicit_trim_releases_whole_blocks_without_changing_threshold(self):
        pool = mod.StreamPoolModel(4096)
        for size in (512, 2048, 1024):
            pool.malloc(size, "s0")
        for bid in (2, 3, 1):
            pool.free(bid, "s0")
        self.assertEqual(pool.stats()["free_bytes"], 3584)
        # A 584-byte excess requires both the first 512 and the next 2048.
        result = pool.trim(target_bytes=3000)
        self.assertEqual(result["released_block_ids"], [1, 2])
        self.assertEqual(result["released_bytes"], 2560)
        self.assertEqual(result["remaining_free_bytes"], 1024)
        self.assertEqual(result["remaining_free_blocks"], 1)
        self.assertEqual(pool.release_threshold, 4096)
        self.assertEqual(pool.malloc(512, "s0")["block_id"], 4)

    def test_default_threshold_and_empty_trim(self):
        pool = self.pool
        self.assertEqual(mod.DEFAULT_RELEASE_THRESHOLD, 0)
        empty = {
            "released_bytes": 0,
            "released_block_ids": [],
            "remaining_free_bytes": 0,
            "remaining_free_blocks": 0,
            "release_threshold": 0,
        }
        self.assertEqual(pool.trim(), empty)
        pool.free(pool.malloc(32, "s0")["block_id"], "s0")
        self.assertEqual(pool.trim()["released_bytes"], 32)
        self.assertEqual(pool.trim(), empty)

    def test_invalid_and_double_free_do_not_tick_or_change_blocks(self):
        pool = self.pool
        bid = pool.malloc(1024, "s0")["block_id"]
        failure = {"ok": False, "reason": "invalid_block_or_already_freed"}
        self.assertEqual(pool.free(999, "s1"), failure)
        self.assertEqual(pool.free(True, "s0"), failure)
        self.assertEqual(pool.free(1.0, "s0"), failure)
        self.assertEqual(pool.clock, {"s0": 1})
        self.assertEqual(pool.free(bid, "s0"), {"ok": True, "reason": "freed"})
        self.assertEqual(pool.free(bid, "s0"), failure)
        self.assertEqual(pool.clock, {"s0": 2})
        self.assertEqual(pool.known, {"s0": {"s0": 2}})
        self.assertEqual(pool.stats()["free_bytes"], 1024)

    def test_missing_wait_does_not_tick_or_authorize_reuse(self):
        pool = self.pool
        bid = pool.malloc(1024, "s0")["block_id"]
        pool.free(bid, "s0")
        result = pool.wait_event("s1", 42)
        self.assertEqual(result, {"ok": False, "reason": "event_not_recorded"})
        self.assertEqual(pool.clock, {"s0": 2})
        self.assertEqual(pool.known, {"s0": {"s0": 2}})
        self.assertEqual(pool.events, {})
        self.assertFalse(pool.malloc(1024, "s1")["reused"])
        self.assertIn(bid, pool.free_pool)

    def test_invalid_numeric_inputs_raise_before_mutation(self):
        pool = mod.StreamPoolModel(4096)
        pool.malloc(128, "s0")
        pool.free(1, "s0")
        before = pool.stats()
        for value in (-1, True, False, 1.5, "2"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "release_threshold"):
                    mod.StreamPoolModel(value)
                with self.assertRaisesRegex(ValueError, "release_threshold"):
                    pool.set_release_threshold(value)
                with self.assertRaisesRegex(ValueError, "target_bytes"):
                    pool.trim(value)
                with self.assertRaisesRegex(ValueError, "event_id"):
                    pool.record_event(value, "s1")
                with self.assertRaisesRegex(ValueError, "event_id"):
                    pool.wait_event("s1", value)
        for size in (0, -1, True, False, 1.5, "2", None):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "size"):
                pool.malloc(size, "s1")
        self.assertEqual(pool.clock, {"s0": 2})
        self.assertEqual(pool.known, {"s0": {"s0": 2}})
        self.assertEqual(pool.events, {})
        self.assertEqual(pool.stats(), before)

    def test_mixed_operations_conserve_blocks_bytes_and_allocation_counts(self):
        pool = self.pool
        a = pool.malloc(64, "s0")
        b = pool.malloc(128, "s0")
        c = pool.malloc(256, "s1")
        pool.free(a["block_id"], "s0")
        pool.free(b["block_id"], "s0")
        pool.record_event(5, "s0")
        pool.wait_event("s1", 5)
        reused = pool.malloc(64, "s1")
        pool.free(c["block_id"], "s1")
        before = pool.stats()
        self.assertEqual(before["live_bytes"] + before["free_bytes"], 64 + 128 + 256)
        self.assertEqual(before["live_blocks"] + before["free_blocks"], 3)

        trimmed = pool.trim(256)
        self.assertEqual(trimmed["released_block_ids"], [b["block_id"]])
        new = pool.malloc(128, "s0")
        self.assertEqual(new["block_id"], 4)
        stats = pool.stats()
        self.assertEqual(stats["live_blocks"], 2)
        self.assertEqual(stats["free_blocks"], 1)
        self.assertEqual(stats["live_bytes"], 192)
        self.assertEqual(stats["free_bytes"], 256)
        self.assertTrue(pool.live_blocks.keys().isdisjoint(pool.free_pool))
        allocations = (a, b, c, reused, new)
        created = [item for item in allocations if not item["reused"]]
        allocated_bytes = sum(item["size"] for item in created)
        retained_bytes = allocated_bytes - trimmed["released_bytes"]
        self.assertEqual(stats["live_bytes"] + stats["free_bytes"], retained_bytes)
        retained_count = len(created) - len(trimmed["released_block_ids"])
        self.assertEqual(stats["live_blocks"] + stats["free_blocks"], retained_count)
        self.assertEqual(stats["total_allocations"], 5)
        self.assertEqual(stats["reused_allocations"], 1)
        self.assertEqual(
            stats["total_allocations"], stats["reused_allocations"] + len(created)
        )


class TestStreamPoolBoundaries(unittest.TestCase):
    def _checked_malloc(self, pool, size, stream):
        # Check the pre-allocation view, before malloc removes the chosen block.
        observed = pool.known.get(stream, {}).copy()
        candidates = pool.free_pool.copy()
        result = pool.malloc(size, stream)
        if result["reused"]:
            block = candidates[result["block_id"]]
            source = block["last_free_stream"]
            if source != stream:
                release = block["release_vector"]
                self.assertGreater(release[source], 0)
                for dependency, version in release.items():
                    self.assertGreaterEqual(observed.get(dependency, 0), version)
        return result

    def test_seeded_1000_step_multistream_conservation(self):
        rng = random.Random(2027)
        pool = mod.StreamPoolModel(1024)
        live = {}
        cached = {}
        allocations = created = created_bytes = cross_stream_reuses = 0
        retired = retired_bytes = 0

        for step in range(1000):
            stream = rng.randrange(4)
            action = rng.randrange(100)
            with self.subTest(step=step, stream=stream, action=action):
                if action < 30 or (action < 60 and not live):
                    size = rng.choice((64, 128, 256, 512))
                    result = self._checked_malloc(pool, size, stream)
                    bid = result["block_id"]
                    allocations += 1
                    if result["reused"]:
                        cached_size, source = cached.pop(bid)
                        self.assertEqual(cached_size, size)
                        if source != stream:
                            cross_stream_reuses += 1
                    else:
                        created += 1
                        created_bytes += size
                        self.assertEqual(bid, created)
                    live[bid] = (size, stream)
                elif action < 60:
                    bid = rng.choice(list(live))
                    size, owner = live.pop(bid)
                    self.assertTrue(pool.free(bid, owner)["ok"])
                    block = pool.free_pool[bid]
                    self.assertEqual(block["last_free_stream"], owner)
                    self.assertEqual(block["release_vector"], pool.known[owner])
                    cached[bid] = (size, owner)
                elif action < 78:
                    # Give each stream a distinct event and form a ring of waits.
                    pool.record_event(stream, stream)
                elif action < 96:
                    pool.wait_event(stream, (stream - 1) % 4)
                else:
                    target = rng.choice((0, 2048, 4096, 8192))
                    result = pool.trim(target_bytes=target)
                    removed = result["released_block_ids"]
                    amount = sum(cached.pop(bid)[0] for bid in removed)
                    self.assertEqual(result["released_bytes"], amount)
                    self.assertLessEqual(sum(n for n, _ in cached.values()), target)
                    retired += len(removed)
                    retired_bytes += amount

                stats = pool.stats()
                self.assertEqual(pool.live_blocks.keys(), live.keys())
                self.assertEqual(pool.free_pool.keys(), cached.keys())
                self.assertTrue(live.keys().isdisjoint(cached))
                self.assertEqual(stats["live_blocks"], len(live))
                self.assertEqual(stats["free_blocks"], len(cached))
                self.assertEqual(stats["release_threshold"], 1024)
                self.assertEqual(
                    stats["live_bytes"], sum(n for n, _ in live.values())
                )
                self.assertEqual(
                    stats["free_bytes"], sum(n for n, _ in cached.values())
                )
                self.assertEqual(
                    stats["live_blocks"] + stats["free_blocks"], created - retired
                )
                self.assertEqual(
                    stats["live_bytes"] + stats["free_bytes"],
                    created_bytes - retired_bytes,
                )
                self.assertEqual(stats["total_allocations"], allocations)
                self.assertEqual(stats["reused_allocations"], allocations - created)
        self.assertGreater(allocations - created, 0)
        self.assertGreater(cross_stream_reuses, 0)
        self.assertGreater(retired, 0)

    def test_every_cross_stream_reuse_observes_the_latest_release_vector(self):
        pool = mod.StreamPoolModel()
        bid = pool.malloc(256, "a")["block_id"]
        # Pass the same block around a cycle with both direct and relayed waits.
        for source, destination in (("a", "b"), ("b", "c"), ("c", "a")) * 4:
            pool.free(bid, source)
            self.assertEqual(
                pool.free_pool[bid]["release_vector"], pool.known[source]
            )
            self.assertLess(
                pool.known.get(destination, {}).get(source, 0), pool.clock[source]
            )
            pool.record_event(0, source)
            if source == "b":
                pool.wait_event("relay", 0)
                pool.record_event(0, "relay")
            pool.wait_event(destination, 0)
            result = self._checked_malloc(pool, 256, destination)
            self.assertTrue(result["reused"])
            self.assertEqual(result["block_id"], bid)
        self.assertEqual(pool.stats()["reused_allocations"], 12)

    def test_explicit_trim_target_expires_before_next_default_trim(self):
        pool = mod.StreamPoolModel(512)
        ids = [pool.malloc(256, 0)["block_id"] for _ in range(4)]
        for bid in ids:
            pool.free(bid, 0)

        above = pool.trim(target_bytes=2048)
        self.assertEqual(above["remaining_free_bytes"], 1024)
        self.assertEqual(above["release_threshold"], 512)
        self.assertEqual(pool.trim()["released_block_ids"], ids[:2])
        below = pool.trim(target_bytes=0)
        self.assertEqual(below["released_block_ids"], ids[2:])
        self.assertEqual(below["release_threshold"], 512)
        self.assertEqual(pool.stats()["release_threshold"], 512)

        new = pool.malloc(512, 0)
        pool.free(new["block_id"], 0)
        self.assertEqual(pool.trim()["remaining_free_bytes"], 512)

    def test_minimum_id_across_same_size_candidates_on_multiple_streams(self):
        pool = mod.StreamPoolModel()
        owners = ("a", "b", "c", "b", "a")
        for stream in owners:
            pool.malloc(256, stream)
        for bid in (5, 3, 4, 1, 2):
            pool.free(bid, owners[bid - 1])
        for event_id, stream in enumerate(("c", "b", "a")):
            pool.record_event(event_id, stream)
            pool.wait_event("reader", event_id)

        for expected in range(1, 6):
            result = self._checked_malloc(pool, 256, "reader")
            self.assertTrue(result["reused"])
            self.assertEqual(result["block_id"], expected)
        self.assertEqual(pool.stats()["free_blocks"], 0)

    def test_repeated_event_records_keep_independent_snapshot_copies(self):
        pool = mod.StreamPoolModel()
        pool.record_event(7, "writer")
        first = pool.events[7]
        pool.wait_event("early", 7)
        pool.record_event(8, "peer")
        pool.wait_event("writer", 8)
        pool.record_event(7, "writer")
        second = pool.events[7]
        pool.record_event(7, "writer")
        third = pool.events[7]
        pool.malloc(64, "writer")

        self.assertIsNot(first, second)
        self.assertIsNot(second, third)
        self.assertIsNot(third, pool.known["writer"])
        self.assertEqual(first, {"writer": 1})
        self.assertEqual(second, {"writer": 3, "peer": 1})
        self.assertEqual(third, {"writer": 4, "peer": 1})
        self.assertEqual(pool.known["writer"], {"writer": 5, "peer": 1})
        self.assertEqual(pool.known["early"], {"early": 1, "writer": 1})
        pool.wait_event("late", 7)
        self.assertEqual(pool.known["late"], {"late": 1, "writer": 4, "peer": 1})


if __name__ == "__main__":
    unittest.main()
