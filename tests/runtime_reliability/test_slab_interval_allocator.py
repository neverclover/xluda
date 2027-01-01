import importlib.util
import random
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "slab_interval_allocator", ROOT / "tools" / "slab_interval_allocator.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)
SlabAllocator = MODULE.SlabAllocator


class SlabIntervalAllocatorTests(unittest.TestCase):
    def make_small(self, **kwargs):
        options = {
            "slab_size_bytes": 1024,
            "align_bytes": 64,
            "large_threshold_bytes": 512,
            "max_cached_slabs": 2,
            "max_cached_bytes": 4096,
            "large_slab_size_bytes": 2048,
        }
        options.update(kwargs)
        return SlabAllocator(**options)

    def assert_accounting(self, allocator):
        stats = allocator.stats()
        self.assertEqual(stats["active_bytes"] + stats["free_bytes"], stats["reserved_bytes"])
        self.assertEqual(allocator.check_invariants(), [])

    def test_constructor_rejects_invalid_values(self):
        bad = [True, 0, -1, 1.5]
        for value in bad:
            with self.assertRaises(ValueError):
                SlabAllocator(slab_size_bytes=value)
        with self.assertRaises(ValueError):
            SlabAllocator(align_bytes=3)
        with self.assertRaises(ValueError):
            SlabAllocator(slab_size_bytes=1000, align_bytes=64)
        with self.assertRaises(ValueError):
            SlabAllocator(max_cached_slabs=-1)
        with self.assertRaises(ValueError):
            SlabAllocator(max_cached_bytes=-1)
        with self.assertRaises(ValueError):
            SlabAllocator(large_slab_size_bytes=512)
        with self.assertRaises(ValueError):
            SlabAllocator(max_total_slabs=0)

    def test_anchor_offsets_and_coalescing(self):
        allocator = self.make_small()
        first = allocator.alloc(100)
        second = allocator.alloc(100)
        self.assertEqual(first["slab_offset"], 0)
        self.assertEqual(second["slab_offset"], 128)
        slab = allocator._slabs[first["slab_id"]]
        self.assertEqual(slab["free_intervals"], [(100, 28), (228, 796)])
        allocator.free(first["alloc_id"])
        allocator.free(second["alloc_id"])
        self.assertEqual(slab["free_intervals"], [(0, 1024)])
        self.assertEqual(allocator.check_invariants(), [])

    def test_coalescing_reverse_and_middle_release_order(self):
        def run(order):
            allocator = self.make_small(large_threshold_bytes=900)
            handles = [allocator.alloc(64) for _ in range(4)]
            for index in order:
                allocator.free(handles[index]["alloc_id"])
            slab = allocator._slabs[handles[0]["slab_id"]]
            self.assertEqual(slab["free_intervals"], [(0, 1024)])
            self.assertEqual(allocator.check_invariants(), [])
            return allocator.stats()

        first = run([1, 2, 0, 3])
        second = run([3, 2, 1, 0])
        self.assertEqual(first["cached_empty_bytes"], second["cached_empty_bytes"])
        self.assertEqual(first["total_os_slabs_released"], second["total_os_slabs_released"])

    def test_best_fit_uses_total_fragmentation_score(self):
        allocator = SlabAllocator(
            slab_size_bytes=256,
            align_bytes=16,
            large_threshold_bytes=1000,
            max_cached_slabs=2,
            max_cached_bytes=1024,
        )
        handles = [allocator.alloc(32) for _ in range(8)]
        for index in (1, 2, 3, 5, 6):
            allocator.free(handles[index]["alloc_id"])
        chosen = allocator.alloc(32, align_bytes=64)
        self.assertEqual(chosen["slab_offset"], 192)
        self.assertEqual(allocator.check_invariants(), [])

    def test_large_requests_are_isolated_from_small_slabs(self):
        allocator = self.make_small()
        large = allocator.alloc(512)
        small = allocator.alloc(100)
        self.assertTrue(large["is_large"])
        self.assertFalse(small["is_large"])
        self.assertNotEqual(large["slab_id"], small["slab_id"])
        self.assertEqual(allocator._slabs[large["slab_id"]]["is_large"], True)
        self.assertEqual(allocator._slabs[small["slab_id"]]["is_large"], False)
        result = allocator.free(large["alloc_id"])
        self.assertFalse(result["slab_released_to_os"])
        self.assertEqual(allocator.stats()["cached_empty_slabs"], 1)
        self.assertEqual(allocator.check_invariants(), [])

    def test_zero_cache_releases_last_block_immediately(self):
        allocator = self.make_small(max_cached_slabs=0, max_cached_bytes=4096)
        handle = allocator.alloc(100)
        result = allocator.free(handle["alloc_id"])
        self.assertTrue(result["slab_released_to_os"])
        self.assertEqual(allocator.stats()["live_slabs"], 0)
        self.assertEqual(allocator.check_invariants(), [])

    def test_lru_cache_eviction_and_recent_release(self):
        allocator = SlabAllocator(
            slab_size_bytes=256,
            align_bytes=16,
            large_threshold_bytes=1000,
            max_cached_slabs=2,
            max_cached_bytes=2048,
            large_slab_size_bytes=256,
        )
        handles = [allocator.alloc(200) for _ in range(3)]
        ids = [item["slab_id"] for item in handles]
        allocator.free(handles[0]["alloc_id"])
        allocator.free(handles[1]["alloc_id"])
        allocator.free(handles[2]["alloc_id"])
        self.assertNotIn(ids[0], allocator._slabs)
        self.assertIn(ids[1], allocator._slabs)
        self.assertIn(ids[2], allocator._slabs)
        reused = allocator.alloc(200)
        self.assertEqual(reused["slab_id"], ids[1])
        allocator.free(reused["alloc_id"])
        new_handle = allocator.alloc(300)
        allocator.free(new_handle["alloc_id"])
        self.assertNotIn(ids[2], allocator._slabs)
        self.assertIn(ids[1], allocator._slabs)
        self.assertEqual(allocator.check_invariants(), [])

    def test_trim_to_releases_only_empty_slabs(self):
        allocator = SlabAllocator(
            slab_size_bytes=256,
            align_bytes=16,
            large_threshold_bytes=1000,
            max_cached_slabs=4,
            max_cached_bytes=2048,
        )
        active = allocator.alloc(200)
        empty_a = allocator.alloc(200)
        empty_b = allocator.alloc(200)
        allocator.free(empty_a["alloc_id"])
        allocator.free(empty_b["alloc_id"])
        result = allocator.trim_to(0)
        self.assertEqual(result["released_bytes"], 512)
        self.assertEqual(result["released_slab_ids"], sorted([empty_a["slab_id"], empty_b["slab_id"]]))
        self.assertIn(active["slab_id"], allocator._slabs)
        self.assertEqual(result["cached_empty_bytes_after"], 0)
        self.assertEqual(allocator.check_invariants(), [])

    def test_max_total_slabs_pressure_reclaims_empty_then_fails_cleanly(self):
        allocator = SlabAllocator(
            slab_size_bytes=256,
            align_bytes=16,
            large_threshold_bytes=1000,
            max_cached_slabs=2,
            max_cached_bytes=1024,
            max_total_slabs=2,
        )
        first = allocator.alloc(200)
        second = allocator.alloc(200)
        allocator.free(first["alloc_id"])
        replacement = allocator.alloc(200)
        self.assertEqual(replacement["slab_id"], first["slab_id"])
        with self.assertRaises(MemoryError):
            allocator.alloc(200)
        self.assertEqual(allocator.check_invariants(), [])
        self.assertEqual(allocator.stats()["active_allocations"], 2)
        allocator.free(second["alloc_id"])
        allocator.free(replacement["alloc_id"])

    def test_double_and_unknown_free_raise(self):
        allocator = self.make_small()
        handle = allocator.alloc(64)
        allocator.free(handle["alloc_id"])
        with self.assertRaises(ValueError):
            allocator.free(handle["alloc_id"])
        with self.assertRaises(ValueError):
            allocator.free(999999)

    def test_returned_handle_is_isolated_from_internal_state(self):
        allocator = self.make_small()
        handle = allocator.alloc(64)
        handle["slab_id"] = 999999
        handle["slab_offset"] = 777
        self.assertEqual(allocator._allocations[handle["alloc_id"]]["slab_id"], 1)
        self.assertEqual(allocator._allocations[handle["alloc_id"]]["slab_offset"], 0)
        self.assertEqual(allocator.check_invariants(), [])

    def test_alignment_override_and_va_bump(self):
        allocator = SlabAllocator(
            slab_size_bytes=256,
            align_bytes=16,
            large_threshold_bytes=200,
            large_slab_size_bytes=512,
        )
        first = allocator.alloc(16, align_bytes=8)
        second = allocator.alloc(200, align_bytes=32)
        self.assertEqual(first["slab_offset"] % 8, 0)
        self.assertEqual(second["slab_offset"] % 32, 0)
        self.assertGreaterEqual(second["va_offset"], first["va_offset"] + first["size"])
        with self.assertRaises(ValueError):
            allocator.alloc(8, align_bytes=512)

    def test_large_request_grows_dedicated_slab(self):
        allocator = SlabAllocator(
            slab_size_bytes=256,
            align_bytes=16,
            large_threshold_bytes=128,
            large_slab_size_bytes=256,
        )
        handle = allocator.alloc(777)
        slab = allocator._slabs[handle["slab_id"]]
        self.assertTrue(slab["is_large"])
        self.assertEqual(slab["size_bytes"], 784)
        self.assertEqual(handle["slab_offset"], 0)
        self.assertEqual(allocator.check_invariants(), [])

    def test_release_all_empty_keeps_active_allocations(self):
        allocator = self.make_small(large_threshold_bytes=900)
        active = allocator.alloc(600)
        empty = allocator.alloc(600)
        allocator.free(empty["alloc_id"])
        released = allocator.release_all_empty()
        self.assertEqual(released, [empty["slab_id"]])
        self.assertIn(active["slab_id"], allocator._slabs)
        self.assertEqual(allocator.stats()["active_allocations"], 1)
        self.assertEqual(allocator.check_invariants(), [])

    def test_randomized_operations_preserve_invariants(self):
        for seed in range(6):
            rng = random.Random(seed)
            allocator = SlabAllocator(
                slab_size_bytes=512,
                align_bytes=16,
                large_threshold_bytes=384,
                max_cached_slabs=3,
                max_cached_bytes=3072,
                large_slab_size_bytes=1024,
                max_total_slabs=24,
            )
            active = []
            for _ in range(500):
                choice = rng.randrange(10)
                if choice < 6 or not active:
                    size = rng.randint(1, 300)
                    align = rng.choice([1, 2, 4, 8, 16, 32, 64, 128, 256])
                    try:
                        active.append(allocator.alloc(size, align_bytes=align))
                    except MemoryError:
                        pass
                elif choice < 9:
                    index = rng.randrange(len(active))
                    handle = active.pop(index)
                    allocator.free(handle["alloc_id"])
                else:
                    allocator.trim_to(rng.choice([0, 512, 1024, 2048, 4096]))
                stats = allocator.stats()
                self.assertEqual(stats["active_bytes"] + stats["free_bytes"], stats["reserved_bytes"])
                self.assertEqual(allocator.check_invariants(), [])
            for handle in list(active):
                allocator.free(handle["alloc_id"])
            self.assertEqual(allocator.check_invariants(), [])

    def test_requested_alignment_variants_are_exact(self):
        allocator = SlabAllocator(
            slab_size_bytes=1024,
            align_bytes=64,
            large_threshold_bytes=900,
            max_cached_slabs=2,
            max_cached_bytes=2048,
        )
        handles = [
            allocator.alloc(17, align_bytes=64),
            allocator.alloc(17, align_bytes=128),
            allocator.alloc(17, align_bytes=256),
        ]
        for handle, align in zip(handles, (64, 128, 256)):
            self.assertEqual(handle["slab_offset"] % align, 0)
            self.assertEqual(handle["align"], align)
        self.assertEqual(allocator.check_invariants(), [])

    def test_mixed_slab_va_ranges_never_overlap_after_release(self):
        allocator = SlabAllocator(
            slab_size_bytes=1024,
            align_bytes=64,
            large_threshold_bytes=512,
            large_slab_size_bytes=2048,
            max_cached_slabs=3,
            max_cached_bytes=4096,
        )
        small = allocator.alloc(100)
        large = allocator.alloc(512)
        allocator.free(large["alloc_id"])
        slabs = list(allocator._slabs.values())
        ranges = [(s["va_base"], s["va_base"] + s["size_bytes"]) for s in slabs]
        for index, (start, end) in enumerate(ranges):
            for other_start, other_end in ranges[index + 1 :]:
                self.assertTrue(end <= other_start or other_end <= start)
        self.assertIn(small["slab_id"], allocator._slabs)
        self.assertEqual(allocator.check_invariants(), [])

    def test_trim_zero_evicts_all_empty_slabs_and_keeps_active(self):
        allocator = SlabAllocator(
            slab_size_bytes=1024,
            align_bytes=64,
            large_threshold_bytes=900,
            max_cached_slabs=4,
            max_cached_bytes=4096,
        )
        active = allocator.alloc(600)
        empty_a = allocator.alloc(600)
        empty_b = allocator.alloc(600)
        allocator.free(empty_a["alloc_id"])
        allocator.free(empty_b["alloc_id"])
        result = allocator.trim_to(0)
        self.assertEqual(result["released_slab_ids"], sorted([empty_a["slab_id"], empty_b["slab_id"]]))
        self.assertEqual(result["released_bytes"], 2048)
        self.assertIn(active["slab_id"], allocator._slabs)
        self.assertEqual(result["cached_empty_count_after"], 0)
        self.assertEqual(allocator.check_invariants(), [])

    def test_randomized_total_slab_accounting_for_1000_operations(self):
        rng = random.Random(1000)
        allocator = SlabAllocator(
            slab_size_bytes=512,
            align_bytes=16,
            large_threshold_bytes=384,
            max_cached_slabs=3,
            max_cached_bytes=3072,
            large_slab_size_bytes=1024,
            max_total_slabs=24,
        )
        active = []
        for _ in range(1000):
            if not active or rng.randrange(10) < 6:
                try:
                    active.append(
                        allocator.alloc(
                            rng.randint(1, 300),
                            align_bytes=rng.choice([1, 2, 4, 8, 16, 32, 64, 128, 256]),
                        )
                    )
                except MemoryError:
                    pass
            elif rng.randrange(10) < 9:
                handle = active.pop(rng.randrange(len(active)))
                allocator.free(handle["alloc_id"])
            else:
                allocator.trim_to(rng.choice([0, 512, 1024, 2048, 4096]))
            stats = allocator.stats()
            self.assertEqual(
                stats["total_os_slabs_allocated"] - stats["total_os_slabs_released"],
                stats["live_slabs"],
            )
            self.assertEqual(allocator.check_invariants(), [])

    def test_constructor_boundary_rejections_are_value_errors(self):
        with self.assertRaises(ValueError):
            SlabAllocator(align_bytes=48)
        with self.assertRaises(ValueError):
            SlabAllocator(slab_size_bytes=1000, align_bytes=64)
        with self.assertRaises(ValueError):
            SlabAllocator(max_cached_slabs=-1)
        with self.assertRaises(ValueError):
            SlabAllocator(max_cached_bytes=-1)


if __name__ == "__main__":
    unittest.main()
