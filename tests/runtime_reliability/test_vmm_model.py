"""Offline VMM contract tests. Load the file without importing cuda_a770."""

import importlib.util
import random
import sys
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "python/cuda_a770/_vmm_model.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_vmm_model", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

G = 2 * 1024 * 1024


class TestVMMModel(unittest.TestCase):
    def setUp(self):
        self.vm = mod.VMMModel(va_base=0, va_size=8 * G)

    def assertRejected(self, reason, operation, *args):
        """A rejected operation must leave all state, including IDs, unchanged."""
        before = deepcopy(vars(self.vm))
        self.assertEqual(operation(*args), {"ok": False, "reason": reason})
        self.assertEqual(vars(self.vm), before)

    def test_rounding_boundaries(self):
        round_up = mod.round_up_to_granularity
        self.assertEqual(round_up(1, G), 2097152)
        self.assertEqual(round_up(2097151, G), 2097152)
        self.assertEqual(round_up(2097152, G), 2097152)
        self.assertEqual(round_up(2097153, G), 4194304)
        self.assertEqual(round_up(10, 3), 12)
        for bad in (0, -1, 1.0, True, "1", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    round_up(bad, G)
                with self.assertRaises(ValueError):
                    round_up(G, bad)
                with self.assertRaises(ValueError):
                    self.vm.reserve(bad)
                with self.assertRaises(ValueError):
                    self.vm.create_physical(bad)
        self.assertEqual(self.vm.reserved_ranges, [])
        self.assertEqual(self.vm.physical_handles, {})

    def test_configuration_and_non_power_of_two_granularity(self):
        for kwargs in (
            {"granularity": 0}, {"granularity": -1}, {"granularity": True},
            {"va_base": -G}, {"va_base": 1}, {"va_base": 0.0},
            {"va_size": 0}, {"va_size": -G}, {"va_size": G + 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                mod.VMMModel(**kwargs)
        vm = mod.VMMModel(granularity=3, va_base=6, va_size=9)
        self.assertEqual(vm.reserve(4), {
            "ok": True, "va_start": 6, "size": 6, "reason": "reserved",
        })
        self.assertEqual(vm.reserve(1)["va_start"], 12)

    def test_reserve_first_fit_reuses_middle_hole(self):
        vm = mod.VMMModel()
        base = 0x100000000
        self.assertEqual(vm.reserve(1), {
            "ok": True, "va_start": base, "size": G, "reason": "reserved",
        })
        middle = vm.reserve(G + 1)
        self.assertEqual(middle["va_start"], base + G)
        self.assertEqual(middle["size"], 2 * G)
        self.assertEqual(vm.reserve(G)["va_start"], base + 3 * G)
        self.assertEqual(vm.unmap_and_free_reservation(base + G, G + 1),
                         {"ok": True, "reason": "unreserved"})
        self.assertEqual(vm.reserve(3 * G)["va_start"], base + 4 * G)
        self.assertEqual(vm.reserve(1)["va_start"], base + G)
        self.assertEqual(vm.reserve(G)["va_start"], base + 2 * G)

    def test_exhaustion_and_fragmentation(self):
        vm = mod.VMMModel(va_base=0, va_size=3 * G)
        for start in (0, G, 2 * G):
            self.assertEqual(vm.reserve(G)["va_start"], start)
        exhausted = {
            "ok": False, "va_start": None, "size": 0,
            "reason": "out_of_virtual_address_space",
        }
        self.assertEqual(vm.reserve(1), exhausted)
        self.assertTrue(vm.unmap_and_free_reservation(0, G)["ok"])
        self.assertTrue(vm.unmap_and_free_reservation(2 * G, G)["ok"])
        self.assertEqual(vm.reserve(2 * G), exhausted)
        self.assertEqual(vm.reserved_ranges, [(G, 2 * G)])
        self.assertEqual(vm.reserve(G)["va_start"], 0)

    def test_free_requires_exact_rounded_reservation(self):
        vm = self.vm
        vm.reserve(G + 1)
        for start, size in ((0, G), (G, G), (1, 2 * G), (0, 3 * G)):
            with self.subTest(start=start, size=size):
                self.assertRejected("partial_or_unaligned_free_not_supported",
                                    vm.unmap_and_free_reservation, start, size)
        self.assertRejected("invalid_address_range", vm.unmap_and_free_reservation, 2 * G, G)
        self.assertEqual(vm.unmap_and_free_reservation(0, G + 1),
                         {"ok": True, "reason": "unreserved"})
        self.assertRejected("invalid_address_range", vm.unmap_and_free_reservation, 0, 2 * G)

    def test_permissions_are_half_open_and_last_write_wins(self):
        vm = self.vm
        self.assertEqual((mod.ACCESS_READ, mod.ACCESS_WRITE, mod.ACCESS_RW), (1, 2, 3))
        self.assertEqual(vm.reserve(3 * G)["va_start"], 0)
        self.assertIsNone(vm.get_effective_access(0))
        handle = vm.create_physical(3 * G + 1)
        self.assertEqual(handle, 1)
        self.assertEqual(vm.physical_handles[handle], {
            "alloc_size": 4 * G, "mapped_refs": 0, "released": False,
        })
        self.assertEqual(vm.map(0, 3 * G, handle, offset=G),
                         {"ok": True, "map_id": 1, "reason": "mapped"})
        self.assertEqual(vm.mappings, [{
            "map_id": 1, "handle": 1, "va_start": 0, "size": 3 * G,
            "offset": G, "flags": 3,
        }])
        self.assertEqual(vm.get_effective_access(G), mod.ACCESS_RW)
        self.assertEqual(vm.set_access(G, G, mod.ACCESS_READ),
                         {"ok": True, "reason": "access_set", "flags": 1})
        self.assertEqual(vm.get_effective_access(G - 1), mod.ACCESS_RW)
        self.assertEqual(vm.get_effective_access(G), 1)
        self.assertEqual(vm.get_effective_access(2 * G - 1), 1)
        self.assertEqual(vm.get_effective_access(2 * G), mod.ACCESS_RW)
        self.assertIsNone(vm.get_effective_access(3 * G))
        self.assertTrue(vm.set_access(G, G, mod.ACCESS_RW)["ok"])
        self.assertEqual(vm.get_effective_access(G), 3)
        self.assertTrue(vm.set_access(0, 2 * G, mod.ACCESS_WRITE)["ok"])
        self.assertEqual(vm.get_effective_access(G + 1), 2)
        self.assertEqual(vm.get_effective_access(2 * G), 3)
        with self.assertRaises(TypeError):
            vm.get_effective_access(1.0)

    def test_map_alignment_failure_is_atomic(self):
        vm = self.vm
        vm.reserve(2 * G)
        handle = vm.create_physical(2 * G)
        for start, size, offset in (
            (0, G - 1, 0), (1, G, 0), (0, G, 1), (0, G, -G),
            (0, 0, 0), (0, -G, 0), (0, float(G), 0), (False, G, 0),
        ):
            with self.subTest(start=start, size=size, offset=offset):
                self.assertRejected("alignment_or_size_invalid", vm.map,
                                    start, size, handle, offset)
                self.assertEqual(len(vm.mappings), 0)
        self.assertEqual(vm.map(0, G, handle)["map_id"], 1)

    def test_map_bounds_handles_and_overlap(self):
        vm = self.vm
        handle = vm.create_physical(3 * G)
        self.assertRejected("va_not_reserved", vm.map, 0, G, handle)
        vm.reserve(3 * G)
        vm.reserve(G)
        self.assertRejected("va_not_reserved", vm.map, 2 * G, 2 * G, handle)
        self.assertRejected("invalid_or_released_handle", vm.map, 0, G, 99)
        self.assertRejected("invalid_or_released_handle", vm.map, 0, G, True)
        self.assertRejected("physical_range_exceeds_allocation", vm.map, 0, 2 * G, handle, 2 * G)
        self.assertTrue(vm.map(0, 2 * G, handle)["ok"])
        self.assertRejected("va_already_mapped", vm.map, 0, 2 * G, handle)
        self.assertRejected("va_already_mapped", vm.map, G, 2 * G, handle)
        self.assertEqual(vm.map(2 * G, G, handle, 2 * G)["map_id"], 2)
        self.assertEqual(vm.physical_handles[handle]["mapped_refs"], 2)

    def test_set_access_rejects_holes_and_unmapped_edges(self):
        vm = self.vm
        vm.reserve(3 * G)
        handle = vm.create_physical(3 * G)
        self.assertTrue(vm.map(0, G, handle)["ok"])
        self.assertTrue(vm.map(2 * G, G, handle, 2 * G)["ok"])
        # [0, 2 MiB) and [4 MiB, 6 MiB) leave the middle granule unmapped.
        for start, size in ((0, 3 * G), (0, 2 * G), (G, 2 * G), (G, G)):
            with self.subTest(start=start, size=size):
                self.assertRejected("range_not_fully_mapped", vm.set_access,
                                    start, size, mod.ACCESS_READ)
        self.assertEqual(vm.get_effective_access(0), 3)
        self.assertIsNone(vm.get_effective_access(G))
        self.assertEqual(vm.get_effective_access(2 * G), 3)

    def test_set_access_joins_adjacent_mappings_in_address_order(self):
        vm = self.vm
        vm.reserve(2 * G)
        self.assertTrue(vm.map(G, G, vm.create_physical(G))["ok"])
        self.assertTrue(vm.map(0, G, vm.create_physical(G))["ok"])
        self.assertEqual(vm.set_access(0, 2 * G, mod.ACCESS_READ),
                         {"ok": True, "reason": "access_set", "flags": 1})
        self.assertEqual(vm.access_table[-1], (0, 2 * G, 1))
        for addr in (0, G - 1, G, 2 * G - 1):
            self.assertEqual(vm.get_effective_access(addr), 1)
        self.assertIsNone(vm.get_effective_access(2 * G))

    def test_access_range_can_start_and_end_inside_different_mappings(self):
        vm = self.vm
        vm.reserve(4 * G)
        handle = vm.create_physical(4 * G)
        self.assertTrue(vm.map(0, 2 * G, handle)["ok"])
        self.assertTrue(vm.map(2 * G, 2 * G, handle, 2 * G)["ok"])
        self.assertTrue(vm.set_access(G, 2 * G, mod.ACCESS_WRITE)["ok"])
        self.assertEqual(vm.get_effective_access(G - 1), 3)
        self.assertEqual(vm.get_effective_access(G), 2)
        self.assertEqual(vm.get_effective_access(3 * G - 1), 2)
        self.assertEqual(vm.get_effective_access(3 * G), 3)

    def test_invalid_access_flags_and_alignment(self):
        vm = self.vm
        vm.reserve(G)
        self.assertTrue(vm.map(0, G, vm.create_physical(G))["ok"])
        for flags in (0, 4, 7, -1, True, 1.0, None):
            with self.subTest(flags=flags):
                self.assertRejected("invalid_access_flags", vm.set_access, 0, G, flags)
        for start, size in ((1, G), (0, G - 1), (0, 0), (0, -G)):
            with self.subTest(start=start, size=size):
                self.assertRejected("alignment_or_size_invalid", vm.set_access, start, size, 1)

    def test_lifecycle_guards_and_ordered_cleanup(self):
        vm = self.vm
        vm.reserve(2 * G)
        handle = vm.create_physical(G)
        self.assertTrue(vm.map(G, G, handle)["ok"])
        self.assertEqual(vm.physical_handles[handle]["mapped_refs"], 1)
        self.assertRejected("handle_still_mapped", vm.release_physical, handle)
        self.assertRejected("memory_still_mapped", vm.unmap_and_free_reservation, 0, 2 * G)
        self.assertTrue(vm.set_access(G, G, mod.ACCESS_READ)["ok"])
        self.assertEqual(vm.unmap(G, G), {"ok": True, "reason": "unmapped"})
        self.assertEqual(vm.physical_handles[handle]["mapped_refs"], 0)
        self.assertEqual(vm.access_table, [])
        self.assertIsNone(vm.get_effective_access(G))
        self.assertEqual(vm.release_physical(handle), {"ok": True, "reason": "released"})
        self.assertTrue(vm.physical_handles[handle]["released"])
        self.assertEqual(vm.unmap_and_free_reservation(0, 2 * G),
                         {"ok": True, "reason": "unreserved"})
        self.assertIsNone(vm.get_effective_access(G))
        self.assertEqual(vm.reserved_ranges, [])
        self.assertRejected("invalid_or_released_handle", vm.map, G, G, handle)
        self.assertRejected("invalid_or_released_handle", vm.release_physical, handle)
        self.assertRejected("invalid_or_released_handle", vm.release_physical, 42)
        self.assertEqual(vm.create_physical(G), 2)

    def test_unmap_requires_one_whole_mapping(self):
        vm = self.vm
        vm.reserve(3 * G)
        handle = vm.create_physical(2 * G)
        self.assertTrue(vm.map(0, 2 * G, handle)["ok"])
        self.assertTrue(vm.map(2 * G, G, handle)["ok"])
        self.assertRejected("alignment_or_size_invalid", vm.unmap, 1, G)
        self.assertRejected("alignment_or_size_invalid", vm.unmap, 0, G - 1)
        self.assertRejected("partial_unmap_not_supported", vm.unmap, 0, G)
        self.assertRejected("partial_unmap_not_supported", vm.unmap, G, G)
        self.assertRejected("partial_unmap_not_supported", vm.unmap, 0, 3 * G)
        self.assertTrue(vm.unmap(0, 2 * G)["ok"])
        self.assertRejected("mapping_not_found", vm.unmap, 0, 2 * G)
        self.assertEqual(vm.physical_handles[handle]["mapped_refs"], 1)
        self.assertRejected("handle_still_mapped", vm.release_physical, handle)
        self.assertTrue(vm.unmap(2 * G, G)["ok"])
        self.assertTrue(vm.release_physical(handle)["ok"])

    def test_remap_resets_permissions_without_changing_neighbors(self):
        vm = self.vm
        handle = vm.create_physical(G)
        for start in (0, G, 2 * G):
            self.assertEqual(vm.reserve(G)["va_start"], start)
            self.assertTrue(vm.map(start, G, handle)["ok"])
        self.assertTrue(vm.set_access(0, 3 * G, mod.ACCESS_READ)["ok"])
        self.assertTrue(vm.set_access(2 * G, G, mod.ACCESS_WRITE)["ok"])
        self.assertTrue(vm.unmap(G, G)["ok"])
        self.assertIn((0, 3 * G, 1), vm.access_table)
        self.assertIsNone(vm.get_effective_access(G))
        self.assertEqual(vm.map(G, G, handle)["map_id"], 4)
        self.assertEqual(vm.get_effective_access(G), 3)
        self.assertEqual(vm.get_effective_access(G - 1), 1)
        self.assertEqual(vm.get_effective_access(2 * G), 2)
        self.assertTrue(vm.unmap(G, G)["ok"])
        self.assertTrue(vm.unmap_and_free_reservation(G, G)["ok"])
        self.assertFalse(any(lo < 2 * G and hi > G for lo, hi, _ in vm.access_table))
        self.assertEqual(vm.get_effective_access(G - 1), 1)
        self.assertIsNone(vm.get_effective_access(G))
        self.assertEqual(vm.get_effective_access(2 * G), 2)

    def test_partial_unmap_interior_preserves_permissions_and_references(self):
        vm = self.vm
        vm.reserve(5 * G)
        handle = vm.create_physical(5 * G)
        self.assertTrue(vm.map(G, 4 * G, handle, offset=G)["ok"])
        self.assertTrue(vm.set_access(2 * G, 2 * G, mod.ACCESS_READ)["ok"])
        self.assertRejected("partial_unmap_not_supported", vm.unmap, 2 * G, 2 * G)
        self.assertEqual(vm.get_effective_access(2 * G), 1)
        self.assertEqual(vm.get_effective_access(4 * G), 3)
        self.assertEqual(vm.physical_handles[handle]["mapped_refs"], 1)
        self.assertTrue(vm.unmap(G, 4 * G)["ok"])
        self.assertEqual(vm.physical_handles[handle]["mapped_refs"], 0)

    def test_partial_reservation_free_does_not_open_a_hole(self):
        vm = self.vm
        self.assertEqual(vm.reserve(G)["va_start"], 0)
        self.assertEqual(vm.reserve(4 * G)["va_start"], G)
        # Rounding G + 1 up to two pages still leaves a page at each end.
        self.assertRejected("partial_or_unaligned_free_not_supported",
                            vm.unmap_and_free_reservation, 2 * G, G + 1)
        self.assertEqual(vm.reserve(2 * G)["va_start"], 5 * G)
        self.assertTrue(vm.unmap_and_free_reservation(G, 4 * G)["ok"])
        self.assertEqual(vm.reserve(4 * G)["va_start"], G)

    def test_overlapping_access_writes_in_order(self):
        vm = self.vm
        vm.reserve(6 * G)
        handle = vm.create_physical(6 * G)
        self.assertTrue(vm.map(0, 3 * G, handle)["ok"])
        self.assertTrue(vm.map(3 * G, 3 * G, handle, offset=3 * G)["ok"])
        writes = (
            (0, 5, mod.ACCESS_READ,  [1, 1, 1, 1, 1, 3]),
            (2, 6, mod.ACCESS_WRITE, [1, 1, 2, 2, 2, 2]),
            (1, 4, mod.ACCESS_RW,    [1, 3, 3, 3, 2, 2]),
            (3, 5, mod.ACCESS_READ,  [1, 3, 3, 1, 1, 2]),
            (2, 6, mod.ACCESS_WRITE, [1, 3, 2, 2, 2, 2]),
        )
        for lo, hi, flags, expected in writes:
            with self.subTest(lo=lo, hi=hi, flags=flags, expected=expected):
                self.assertTrue(vm.set_access(lo * G, (hi - lo) * G, flags)["ok"])
                for offset in (0, G - 1):
                    actual = [vm.get_effective_access(i * G + offset) for i in range(6)]
                    self.assertEqual(actual, expected)
                self.assertIsNone(vm.get_effective_access(6 * G))

    def test_free_then_reserve_same_va_starts_read_write(self):
        vm = self.vm
        start = vm.reserve(2 * G)["va_start"]
        neighbor = vm.reserve(G)["va_start"]
        old = vm.create_physical(2 * G)
        self.assertTrue(vm.map(start, 2 * G, old)["ok"])
        self.assertTrue(vm.map(neighbor, G, vm.create_physical(G))["ok"])
        self.assertTrue(vm.set_access(start, 3 * G, mod.ACCESS_READ)["ok"])
        self.assertTrue(vm.set_access(start, G, mod.ACCESS_WRITE)["ok"])
        self.assertEqual(vm.get_effective_access(start), 2)
        self.assertEqual(vm.get_effective_access(start + G), 1)
        self.assertTrue(vm.unmap(start, 2 * G)["ok"])
        self.assertTrue(vm.release_physical(old)["ok"])
        self.assertTrue(vm.unmap_and_free_reservation(start, 2 * G)["ok"])
        self.assertTrue(all(lo >= neighbor for lo, _, _ in vm.access_table))
        self.assertEqual(vm.reserve(2 * G)["va_start"], start)
        self.assertIsNone(vm.get_effective_access(start))
        self.assertTrue(vm.map(start, 2 * G, vm.create_physical(2 * G))["ok"])
        for addr in (start, start + G - 1, start + G, neighbor - 1):
            self.assertEqual(vm.get_effective_access(addr), mod.ACCESS_RW)
        self.assertEqual(vm.get_effective_access(neighbor), mod.ACCESS_READ)

    def test_seeded_random_state_machine_500_steps(self):
        rng = random.Random(0xA770)
        # Tiny pages let us check every byte against an independent page array.
        page = 4
        pages = [None] * 12
        vm = mod.VMMModel(granularity=page, va_base=0, va_size=len(pages) * page)
        self.assertTrue(vm.reserve(vm.va_size)["ok"])
        handles = []
        active = {}  # (first page, past last page) -> handle

        for step in range(500):
            actions = ["map", "map", "release"] if handles else []
            if len(handles) < 4:
                actions.append("create")
            if active:
                actions.extend(("unmap", "access", "access"))
            action = rng.choice(actions)
            with self.subTest(step=step, action=action):
                if action == "create":
                    handles.append(vm.create_physical(3 * page))
                elif action == "release":
                    handle = rng.choice(handles)
                    result = vm.release_physical(handle)
                    if handle in active.values():
                        self.assertEqual(result, {"ok": False, "reason": "handle_still_mapped"})
                    else:
                        self.assertTrue(result["ok"])
                        handles.remove(handle)
                elif action == "unmap":
                    lo, hi = rng.choice(list(active))
                    self.assertTrue(vm.unmap(lo * page, (hi - lo) * page)["ok"])
                    del active[lo, hi]
                    pages[lo:hi] = [None] * (hi - lo)
                else:
                    lo = rng.randrange(len(pages))
                    hi = rng.randint(lo + 1, min(lo + 3, len(pages)))
                    start, size = lo * page, (hi - lo) * page
                    if action == "map":
                        handle = rng.choice(handles)
                        result = vm.map(start, size, handle)
                        if all(value is None for value in pages[lo:hi]):
                            self.assertTrue(result["ok"])
                            active[lo, hi] = handle
                            pages[lo:hi] = [mod.ACCESS_RW] * (hi - lo)
                        else:
                            self.assertEqual(result, {"ok": False, "reason": "va_already_mapped"})
                    else:
                        flags = rng.choice((mod.ACCESS_READ, mod.ACCESS_WRITE, mod.ACCESS_RW))
                        result = vm.set_access(start, size, flags)
                        if None not in pages[lo:hi]:
                            self.assertTrue(result["ok"])
                            pages[lo:hi] = [flags] * (hi - lo)
                        else:
                            self.assertEqual(result, {
                                "ok": False, "reason": "range_not_fully_mapped",
                            })

                spans = sorted(
                    (m["va_start"], m["va_start"] + m["size"], m["handle"])
                    for m in vm.mappings
                )
                for left, right in zip(spans, spans[1:]):
                    self.assertLessEqual(left[1], right[0])
                expected = sorted((a * page, b * page, h) for (a, b), h in active.items())
                self.assertEqual(spans, expected)
                refs = Counter(m["handle"] for m in vm.mappings)
                for handle, info in vm.physical_handles.items():
                    self.assertEqual(info["mapped_refs"], refs[handle])
                    self.assertEqual(info["released"], handle not in handles)
                actual = [vm.get_effective_access(addr) for addr in range(vm.va_size)]
                self.assertEqual(actual, [value for value in pages for _ in range(page)])


if __name__ == "__main__":
    unittest.main()
