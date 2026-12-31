"""CPU-only tests for the NVRTC PTX cache reference model."""

import importlib.util
import random
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/nvrtc_cache_policy.py"
spec = importlib.util.spec_from_file_location(
    "_runtime_reliability_nvrtc_cache_policy", TARGET
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class NVRTCCachePolicyTests(unittest.TestCase):
    def test_300_inserts_shrink_in_order_at_the_capacity_boundary(self):
        self.assertEqual((mod.DEFAULT_CAPACITY, mod.DEFAULT_LOW_WATER), (192, 128))
        cache = mod.NVRTCCacheModel(capacity=192, low_water=128)
        keys = [f"k{i}" for i in range(300)]
        batches = {192: keys[:65], 257: keys[65:130]}
        for i, key in enumerate(keys):
            report = cache.put(key, i)
            stats = cache.stats()
            self.assertLessEqual(stats["size"], 192)
            self.assertEqual(stats["full_clears"], 0)
            if i in batches:
                self.assertEqual(stats["size"], 128)
                self.assertEqual(report, {
                    "inserted_or_updated": True,
                    "evicted_keys": batches[i],
                    "evicted_count": 65,
                    "trigger": "count",
                })
            else:
                self.assertEqual(report["trigger"], "none")
                self.assertEqual(report["evicted_count"], 0)
            if i == 191:
                self.assertEqual(stats["size"], 192)

        self.assertEqual(len(cache), 170)
        self.assertEqual(cache.stats()["evictions"], 130)
        self.assertEqual(cache.keys_mru_to_lru(), list(reversed(keys[130:])))
        for key in keys[:64]:
            self.assertEqual(cache.get(key), (None, False))
        for i in range(300 - 128, 300):
            self.assertEqual(cache.get(keys[i]), (i, True))
        self.assertEqual(cache.stats()["hits"], 128)
        self.assertEqual(cache.stats()["misses"], 64)

    def test_periodic_access_protects_ten_hot_kernels(self):
        cache = mod.NVRTCCacheModel()
        for i in range(10):
            cache.put(f"k{i}", i)
        evicted = []
        for i in range(10, 300):
            if i % 10 == 0:
                for hot in range(10):
                    self.assertEqual(cache.get(f"k{hot}"), (hot, True))
            evicted.extend(cache.put(f"k{i}", i)["evicted_keys"])

        self.assertEqual(evicted, [f"k{i}" for i in range(10, 140)])
        for hot in range(10):
            self.assertEqual(cache.get(f"k{hot}"), (hot, True))
        self.assertEqual(cache.get("k10"), (None, False))
        self.assertEqual(cache.get("k139"), (None, False))
        self.assertEqual(cache.get("k140"), (140, True))
        self.assertEqual(cache.full_clears, 0)

    def test_cached_none_and_miss_have_distinct_results(self):
        cache = mod.NVRTCCacheModel()
        self.assertEqual(cache.stats()["hit_rate"], 0.0)
        cache.put("null", None, 5)
        self.assertEqual(cache.get("null"), (None, True))
        self.assertEqual(cache.get("absent", size_hint=-1), (None, False))
        self.assertEqual(cache.get("null", size_hint=50), (None, True))
        self.assertEqual(cache._clock, 3)
        stats = cache.stats()
        self.assertEqual(stats["hits"], 2)
        self.assertEqual(stats["misses"], 1)
        self.assertAlmostEqual(stats["hit_rate"], 2 / 3, delta=1e-12)
        self.assertEqual(stats["total_bytes"], 5)
        self.assertEqual(stats["size"], 1)

    def test_replacement_adjusts_size_and_recency(self):
        cache = mod.NVRTCCacheModel()
        cache.put("a", 1, 10)
        cache.put("b", 2, 5)
        self.assertEqual(cache.stats()["total_bytes"], 15)
        value = object()
        report = cache.put("a", value, 40)
        self.assertEqual(report, {
            "inserted_or_updated": True,
            "evicted_keys": [],
            "evicted_count": 0,
            "trigger": "none",
        })
        self.assertEqual(len(cache), 2)
        self.assertEqual(cache.stats()["total_bytes"], 45)
        self.assertEqual(cache.keys_mru_to_lru(), ["a", "b"])
        self.assertIs(cache.get("a")[0], value)
        self.assertEqual(cache.get("b"), (2, True))
        self.assertEqual(cache.keys_mru_to_lru(), ["b", "a"])
        cache.put("a", 3, 1)
        self.assertEqual(cache._clock, 6)
        self.assertEqual(cache.stats()["size"], 2)
        self.assertEqual(cache.stats()["total_bytes"], 6)
        self.assertEqual(cache.get("a"), (3, True))

    def test_byte_pressure_stops_at_floor_of_proportional_target(self):
        cache = mod.NVRTCCacheModel(6, 4)
        self.assertEqual(cache.set_byte_budget(101), [])
        self.assertEqual(cache.byte_low_water, 67)
        cache.put("a", 1, 12)
        cache.put("b", 2, 23)
        self.assertEqual(cache.put("c", 3, 66)["trigger"], "none")
        self.assertEqual(cache.total_bytes, 101)
        # Removing a leaves 90 bytes, below the budget but above the target.
        report = cache.put("d", 4, 1)
        self.assertEqual(report["trigger"], "bytes")
        self.assertEqual(report["evicted_keys"], ["a", "b"])
        self.assertEqual(report["evicted_count"], 2)
        self.assertEqual(cache.stats()["total_bytes"], 67)
        self.assertEqual(cache.keys_mru_to_lru(), ["d", "c"])

    def test_replacement_can_trigger_byte_eviction(self):
        cache = mod.NVRTCCacheModel(4, 2)
        cache.set_byte_budget(100)
        cache.put("a", 1, 10)
        cache.put("b", 2, 35)
        cache.put("c", 3, 30)
        report = cache.put("a", 4, 40)
        self.assertEqual(report["trigger"], "bytes")
        self.assertEqual(report["evicted_keys"], ["b", "c"])
        self.assertEqual(cache.stats()["total_bytes"], 40)
        self.assertEqual(len(cache), 1)
        self.assertEqual(cache.get("a"), (4, True))

    def test_budget_change_trims_immediately_and_none_disables_it(self):
        cache = mod.NVRTCCacheModel(6, 3)
        for key, size in zip("abcd", [20, 30, 25, 25]):
            cache.put(key, key, size)
        self.assertEqual(cache.set_byte_budget(100), [])
        self.assertEqual(cache.set_byte_budget(80), ["a", "b", "c"])
        self.assertEqual(cache.byte_low_water, 40)
        self.assertEqual(cache.stats()["evictions"], 3)
        self.assertEqual(cache.stats()["total_bytes"], 25)
        self.assertEqual(cache.set_byte_budget(None), [])
        self.assertIsNone(cache.byte_low_water)
        self.assertIsNone(cache.max_total_bytes)
        self.assertEqual(cache.put("e", None, 500)["trigger"], "none")
        self.assertEqual(cache.total_bytes, 525)

    def test_count_and_byte_targets_can_be_reached_in_either_order(self):
        cases = [
            # sizes, trigger, evicted keys, remaining bytes
            ([1, 2, 3, 40, 40], "count", ["a", "b", "c"], 80),
            ([65, 4, 5, 6, 25], "count_and_bytes", ["a", "b", "c"], 31),
            ([10, 10, 10, 45, 45], "count_and_bytes", ["a", "b", "c", "d"], 45),
        ]
        for sizes, trigger, evicted, remaining in cases:
            with self.subTest(sizes=sizes):
                cache = mod.NVRTCCacheModel(4, 2)
                cache.set_byte_budget(100)
                for key, size in zip("abcd", sizes):
                    self.assertEqual(cache.put(key, key, size)["trigger"], "none")
                report = cache.put("e", "e", sizes[-1])
                self.assertEqual(report["trigger"], trigger)
                self.assertEqual(report["evicted_keys"], evicted)
                self.assertEqual(report["evicted_count"], len(evicted))
                self.assertEqual(cache.total_bytes, remaining)
                self.assertEqual(len(cache), 5 - len(evicted))

    def test_zero_byte_target_evicts_oversized_entry_individually(self):
        cache = mod.NVRTCCacheModel(4, 1)
        cache.set_byte_budget(1)
        self.assertEqual(cache.byte_low_water, 0)
        cache.put("empty", None)
        report = cache.put("large", "ptx", 2)
        self.assertEqual(report["evicted_keys"], ["empty", "large"])
        self.assertEqual(cache.stats()["evictions"], 2)
        self.assertEqual(cache.total_bytes, 0)
        self.assertEqual(len(cache), 0)
        self.assertEqual(cache.full_clears, 0)
        with self.assertRaises(AttributeError):
            cache.full_clears = 1

    def test_invalid_limits_and_types(self):
        for capacity, low_water in [
            (0, 1), (4, 4), (4, 5), (4, 0), (4, -1),
            (True, 1), (4, True), (4.0, 1), (4, 1.5), ("4", 1), (4, None),
        ]:
            with self.subTest(capacity=capacity, low_water=low_water):
                with self.assertRaises(ValueError):
                    mod.NVRTCCacheModel(capacity, low_water)

    def test_invalid_writes_preserve_cache_state(self):
        cache = mod.NVRTCCacheModel(4, 2)
        cache.set_byte_budget(20)
        cache.put("a", 1, 5)
        cache.put("b", 2, 6)
        before = cache.stats()
        for size in [-1, True, False, 1.5, "5", None]:
            with self.subTest(size=size):
                with self.assertRaisesRegex(ValueError, "size_bytes"):
                    cache.put("a", None, size)
        for budget in [0, -1, True, False, 20.5, "20"]:
            with self.subTest(budget=budget):
                with self.assertRaisesRegex(ValueError, "max_total_bytes"):
                    cache.set_byte_budget(budget)
        with self.assertRaisesRegex(ValueError, "size_hint"):
            cache.get("a", size_hint=-1)
        with self.assertRaisesRegex(TypeError, "key"):
            cache.put(None, "ptx")
        with self.assertRaisesRegex(TypeError, "key"):
            cache.get(10)
        self.assertEqual(cache.stats(), before)
        self.assertEqual(cache.keys_mru_to_lru(), ["b", "a"])
        self.assertEqual(cache.max_total_bytes, 20)
        self.assertEqual(cache._clock, 2)
        self.assertEqual(cache.get("a"), (1, True))

    def test_trace_preserves_repeated_evictions_and_get_recency(self):
        operations = [
            {"op": "put", "key": key, "value": None, "size": i}
            for i, key in enumerate("abcdabc", start=1)
        ]
        operations.extend([
            {"op": "put", "key": "d", "value": "ptx"},
            {"op": "get", "key": "a"},
            {"op": "get", "key": "c"},
        ])
        result = mod.replay_trace(operations, capacity=3, low_water=2)
        self.assertEqual(result, {
            "size": 2,
            "total_bytes": 7,
            "hits": 1,
            "misses": 1,
            "evictions": 6,
            "full_clears": 0,
            "hit_rate": 0.5,
            "all_evicted_keys": ["a", "b", "c", "d", "a", "b"],
            "final_keys_mru_to_lru": ["c", "d"],
        })

    def test_seeded_500_operation_trace_is_deterministic(self):
        rng = random.Random(42)
        operations = []
        for i in range(500):
            key = f"k{rng.randrange(1000)}"
            if rng.random() < 0.6:
                operations.append({"op": "put", "key": key, "value": i, "size": i + 1})
            else:
                operations.append({"op": "get", "key": key})

        first = mod.replay_trace(operations)
        second = mod.replay_trace(operations)
        self.assertEqual(len(operations), 500)
        self.assertEqual(first, second)
        self.assertEqual(first["full_clears"], 0)
        self.assertGreater(first["hits"], 0)
        self.assertGreater(first["misses"], 0)
        self.assertGreater(first["evictions"], 0)
        self.assertEqual(first["evictions"], len(first["all_evicted_keys"]))
        self.assertEqual(first["size"], len(first["final_keys_mru_to_lru"]))

    def test_malformed_trace_is_rejected(self):
        with self.assertRaisesRegex(TypeError, "list"):
            mod.replay_trace({})
        with self.assertRaisesRegex(TypeError, "dictionary"):
            mod.replay_trace([None])
        with self.assertRaisesRegex(ValueError, "unknown op"):
            mod.replay_trace([{"op": "delete", "key": "a"}])
        for field, record in [
            ("op", {"key": "a"}),
            ("key", {"op": "get"}),
            ("value", {"op": "put", "key": "a"}),
        ]:
            with self.subTest(field=field):
                with self.assertRaisesRegex(KeyError, field):
                    mod.replay_trace([record])
        with self.assertRaisesRegex(TypeError, r"operations\[0\].*key"):
            mod.replay_trace([{"op": "get", "key": 123}])
        with self.assertRaisesRegex(ValueError, r"operations\[1\].*size_bytes"):
            mod.replay_trace([
                {"op": "get", "key": "a"},
                {"op": "put", "key": "a", "value": 0, "size": -1},
            ])

    def test_key_type_and_presence_boundaries(self):
        from collections import defaultdict

        cache = mod.NVRTCCacheModel()
        for key in ("", " ", "核函数"):
            cache.put(key, key)
            self.assertEqual(cache.get(key), (key, True))
        before = cache.stats()
        for key in (None, False, 0, 1.5, b"ptx", ("ptx",), [], {}):
            with self.subTest(key=key):
                with self.assertRaisesRegex(TypeError, "key"):
                    cache.get(key)
                with self.assertRaisesRegex(TypeError, "key"):
                    cache.put(key, "ptx")
        self.assertEqual(cache.stats(), before)
        self.assertEqual(cache.keys_mru_to_lru(), ["核函数", " ", ""])

        # A missing key must not be synthesized as a valid empty string.
        for field, fields in [
            ("key", {"op": "get"}),
            ("key", {"op": "put", "value": 7}),
            ("op", {"key": ""}),
            ("value", {"op": "put", "key": ""}),
        ]:
            with self.subTest(fields=fields):
                record = defaultdict(str, fields)
                with self.assertRaisesRegex(KeyError, field):
                    mod.replay_trace([record])
                self.assertEqual(record, fields)
        put = defaultdict(str, op="put", key="", value=None)
        result = mod.replay_trace([put, {"op": "get", "key": ""}])
        self.assertEqual(result["hits"], 1)
        self.assertEqual(result["final_keys_mru_to_lru"], [""])
        self.assertNotIn("size", put)

    def test_byte_budget_switch_cancel_and_reenable(self):
        cache = mod.NVRTCCacheModel(6, 3)
        self.assertEqual(cache.set_byte_budget(60), [])
        for key, size in zip("abc", [25, 20, 15]):
            cache.put(key, key, size)
        self.assertEqual(cache.get("a"), ("a", True))
        self.assertEqual(cache.set_byte_budget(120), [])
        self.assertEqual(cache.put("d", "d", 30)["trigger"], "none")
        self.assertEqual(cache.total_bytes, 90)
        self.assertEqual(cache.set_byte_budget(80), ["b", "c", "a"])
        self.assertEqual(cache.byte_low_water, 40)
        self.assertEqual(cache.keys_mru_to_lru(), ["d"])

        self.assertEqual(cache.set_byte_budget(None), [])
        self.assertIsNone(cache.byte_low_water)
        cache.put("e", "e", 50)
        self.assertEqual(cache.put("f", "f", 20)["trigger"], "none")
        self.assertEqual(cache.total_bytes, 100)
        self.assertEqual(cache.set_byte_budget(100), [])
        self.assertEqual(cache.get("d"), ("d", True))
        self.assertEqual(cache.set_byte_budget(99), ["e", "f"])
        self.assertEqual(cache.byte_low_water, 49)
        self.assertEqual(cache.keys_mru_to_lru(), ["d"])
        self.assertEqual(cache.total_bytes, 30)
        self.assertEqual(cache.stats()["evictions"], 5)

    def test_evictions_equal_sum_of_all_put_reports(self):
        cache = mod.NVRTCCacheModel(4, 2)
        cache.set_byte_budget(100)
        counts = []
        triggers = set()
        for _ in range(100):
            for size in (10, 21):
                # The fifth insert exceeds count alone or both limits.
                # Growing the remaining "d" then evicts both residents.
                for key, size_bytes in zip("abcded", [size] * 5 + [95]):
                    report = cache.put(key, key, size_bytes)
                    triggers.add(report["trigger"])
                    counts.append(report["evicted_count"])
                    self.assertEqual(
                        report["evicted_count"], len(report["evicted_keys"])
                    )
                self.assertEqual(len(cache), 0)
        self.assertEqual(triggers, {"none", "count", "bytes", "count_and_bytes"})
        self.assertEqual(sum(counts), 1000)
        self.assertEqual(cache.stats()["evictions"], sum(counts))
        self.assertEqual(cache.stats()["full_clears"], 0)

    def test_minimum_capacity_mru_churn(self):
        cache = mod.NVRTCCacheModel(capacity=2, low_water=1)
        cache.put("k0", 0)
        for i in range(1, 257):
            prior, newest = f"k{i - 1}", f"k{i}"
            self.assertEqual(cache.put("cold", None)["trigger"], "none")
            self.assertEqual(cache.keys_mru_to_lru(), ["cold", prior])
            self.assertEqual(cache.get(prior), (i - 1, True))
            self.assertEqual(cache.keys_mru_to_lru(), [prior, "cold"])
            report = cache.put(newest, i)
            self.assertEqual(report["trigger"], "count")
            self.assertEqual(report["evicted_keys"], ["cold", prior])
            self.assertEqual(cache.get(prior), (None, False))
            self.assertEqual(cache.keys_mru_to_lru(), [newest])
        self.assertEqual(cache.stats()["evictions"], 512)
        self.assertEqual(cache.stats()["full_clears"], 0)

    def test_stats_returns_independent_snapshots(self):
        cache = mod.NVRTCCacheModel(2, 1)
        cache.put("a", None, 4)
        cache.put("b", "ptx", 7)
        cache.get("a")
        cache.get("missing")
        expected = {
            "size": 2, "total_bytes": 11, "hits": 1, "misses": 1,
            "evictions": 0, "full_clears": 0, "hit_rate": 0.5,
        }
        snapshot = cache.stats()
        edited = cache.stats()
        self.assertIsNot(snapshot, edited)
        edited.update({field: -1 for field in expected})
        del edited["size"]
        edited["extra"] = []
        self.assertEqual(cache.stats(), expected)
        self.assertEqual(snapshot, expected)
        self.assertEqual(cache.put("c", None, 8)["evicted_keys"], ["b", "a"])
        self.assertEqual(cache.stats()["total_bytes"], 8)
        self.assertEqual(cache.stats()["evictions"], 2)
        self.assertEqual(snapshot, expected)


if __name__ == "__main__":
    unittest.main()
