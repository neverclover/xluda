"""CPU-only contract tests for the VMM access window oracle."""

import importlib.util
import random
import unittest
from copy import deepcopy
from itertools import permutations
from pathlib import Path


TARGET = Path(__file__).resolve().parents[2] / "tools/vmem_access_window_model.py"
spec = importlib.util.spec_from_file_location("vmem_access_window_model", TARGET)
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)

PAGE_SIZE = 4096


def segment(start, size, handle="a", access=3):
    return {"start": start, "size": size, "handle": handle, "access": access}


def desc(device=0, flags=1):
    return {"device": device, "flags": flags}


class TestDescriptors(unittest.TestCase):
    def test_cuda_values(self):
        self.assertEqual((model.PROT_NONE, model.PROT_READ, model.PROT_READWRITE), (0, 1, 3))
        self.assertEqual((model.ERROR_SUCCESS, model.ERROR_INVALID_VALUE), (0, 1))
        self.assertEqual((model.ERROR_INVALID_DEVICE, model.ERROR_NOT_SUPPORTED), (200, 801))

    def test_only_defined_flag_combinations(self):
        for flags in (0, 1, 3):
            with self.subTest(flags=flags):
                self.assertEqual(model.validate_access_desc([desc(flags=flags)]), [])
        for flags in (2, 4, 7, -1, True, False, 1.0, "1", None, []):
            with self.subTest(flags=flags):
                errors = model.validate_access_desc([desc(flags=flags)])
                self.assertIn("flags", " ".join(errors))

    def test_device_must_be_nonnegative_integer(self):
        for device in (True, False, -1, 0.0, None, "0"):
            with self.subTest(device=device):
                self.assertIn("device", " ".join(model.validate_access_desc([desc(device)])))

    def test_list_and_entry_shapes(self):
        self.assertIn("empty", " ".join(model.validate_access_desc([])))
        for bad in (None, desc(), (desc(),), "descs"):
            with self.subTest(bad=bad):
                self.assertIn("type", " ".join(model.validate_access_desc(bad)))
        for bad in (None, [], {}, {"device": 0}, {"flags": 1}, {**desc(), "extra": 0}):
            with self.subTest(bad=bad):
                self.assertTrue(model.validate_access_desc([desc(), bad]))

    def test_expected_device_applies_to_every_entry(self):
        entries = [desc(2), desc(0)]
        self.assertEqual(model.validate_access_desc(entries), [])
        self.assertEqual(model.validate_access_desc([desc(2)], 2), [])
        self.assertIn("device_mismatch", " ".join(model.validate_access_desc(entries, 2)))
        for bad in (True, False, -1, 0.0, "0"):
            with self.subTest(bad=bad):
                self.assertTrue(model.validate_access_desc([desc()], bad))


class TestMappings(unittest.TestCase):
    def setUp(self):
        self.state = [segment(8, 8, "chunk", 1)]

    def test_map_sorted_touching_with_initial_permissions(self):
        state = model.map_range([], 6, 6, 3, "b", False)["mappings"]
        state = model.map_range(state, 0, 6, 3, "a")["mappings"]
        self.assertEqual(state, [segment(0, 6), segment(6, 6, "b", 0)])

    def test_map_coalesces_both_neighbors_only_if_compatible(self):
        state = [segment(8, 4), segment(0, 4), segment(12, 4, "b"), segment(16, 4, "b", 0)]
        before = deepcopy(state)
        result = model.map_range(state, 4, 4, 4, "a")
        self.assertEqual(result["mappings"], [
            segment(0, 12), segment(12, 4, "b"), segment(16, 4, "b", 0),
        ])
        self.assertEqual(state, before)

    def test_map_rejects_alignment_and_invalid_arguments(self):
        for base, size, granularity in (
            (1, 4, 4), (4, 2, 4), (-4, 4, 4), (0, 0, 4), (0, -4, 4),
            (0, 4, 0), (0, 4, -1), (0, 4, 1.0), (0, 4, True),
            (False, 4, 1), (0, True, 1), (0.0, 4, 1), (0, 4.0, 1),
        ):
            with self.subTest(args=(base, size, granularity)), self.assertRaises(ValueError):
                model.map_range([], base, size, granularity, "a")
        for handle in ("", None, 5):
            with self.subTest(handle=handle), self.assertRaises(ValueError):
                model.map_range([], 0, 4, 4, handle)
        with self.assertRaises(ValueError):
            model.map_range([], 0, 4, 4, "a", 1)

    def test_map_rejects_overlaps_in_both_directions(self):
        before = deepcopy(self.state)
        for base, size in ((4, 8), (12, 8), (8, 8), (9, 1), (0, 16)):
            with self.subTest(base=base, size=size), self.assertRaises(ValueError):
                model.map_range(self.state, base, size, 1, "other")
            self.assertEqual(self.state, before)

    def test_unmap_whole(self):
        self.assertEqual(model.unmap_range(self.state, 8, 8)["mappings"], [])

    def test_unmap_left(self):
        result = model.unmap_range(self.state, 8, 3)
        self.assertEqual(result["mappings"], [segment(11, 5, "chunk", 1)])

    def test_unmap_right(self):
        result = model.unmap_range(self.state, 14, 2)
        self.assertEqual(result["mappings"], [segment(8, 6, "chunk", 1)])

    def test_unmap_middle_preserves_both_sides(self):
        result = model.unmap_range(self.state, 10, 4)
        self.assertEqual(result["mappings"], [
            segment(8, 2, "chunk", 1), segment(14, 2, "chunk", 1),
        ])
        self.assertEqual(self.state, [segment(8, 8, "chunk", 1)])

    def test_unmap_rejects_gaps_and_unmapped_ends(self):
        state = [segment(0, 3), segment(4, 3)]
        for base, size in ((1, 4), (3, 1), (6, 2), (7, 1)):
            with self.subTest(base=base, size=size), self.assertRaises(ValueError):
                model.unmap_range(state, base, size)

    def test_unmap_rejects_crossing_even_touching_input_segments(self):
        for handle in ("a", "b"):
            state = [segment(0, 4), segment(4, 4, handle)]
            with self.subTest(handle=handle), self.assertRaises(ValueError):
                model.unmap_range(state, 3, 2)

    def test_invalid_byte_ranges_for_unmap_and_access(self):
        for base, size in ((-1, 1), (8, 0), (8, -1), (False, 1), (8, True), (8.0, 1), (8, 1.0)):
            with self.subTest(base=base, size=size):
                with self.assertRaises(ValueError):
                    model.unmap_range(self.state, base, size)
                with self.assertRaises(ValueError):
                    model.set_access(self.state, base, size, [desc()])

    def test_rejects_invalid_mapping_state(self):
        for state in (
            [segment(0, 3), segment(2, 3)], [segment(0, 0)], [segment(-1, 4)],
            [segment(0, 2, access=2)], [segment(0, 1, "")], [{}], [None], None,
        ):
            with self.subTest(state=state):
                with self.assertRaises(ValueError):
                    model.map_range(state, 10, 1, 1, "b")
                with self.assertRaises(ValueError):
                    model.unmap_range(state, 0, 1)
                with self.assertRaises(ValueError):
                    model.set_access(state, 0, 1, [desc()])


class TestSetAccess(unittest.TestCase):
    def test_unsupported_returns_801_even_for_no_change(self):
        state = [segment(0, 8)]
        for flags in (0, 1, 3):
            with self.subTest(flags=flags):
                result = model.set_access(state, 1, 6, [desc(flags=flags)])
                self.assertEqual(result, {
                    "ok": False, "error_code": 801, "mappings": [segment(0, 8)],
                    "effective_flags": None, "reason": "protection_change_not_implemented",
                })
                self.assertEqual(state, [segment(0, 8)])

    def test_unsupported_normalizes_input_without_changing_permissions(self):
        state = [segment(3, 2), segment(0, 3), segment(5, 1, "b")]
        before = deepcopy(state)
        result = model.set_access(state, 0, 6, [desc()])
        self.assertEqual(result["mappings"], [segment(0, 5), segment(5, 1, "b")])
        self.assertEqual(state, before)

    def test_descriptor_errors_precede_support_check(self):
        state = [segment(0, 8)]
        for bad in ([], None, [desc(flags=2)], [desc(True)], [desc(), desc(1, 7)]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                model.set_access(state, 0, 8, bad)
        with self.assertRaisesRegex(ValueError, "device_mismatch"):
            model.set_access(state, 0, 8, [desc(1)], expected_device=0)
        self.assertEqual(state, [segment(0, 8)])

    def test_supported_needs_valid_matching_device(self):
        state = [segment(0, 8)]
        for device in (None, False, True, -1, 0.0, 1, "0"):
            with self.subTest(device=device), self.assertRaises(ValueError):
                model.set_access(state, 0, 8, [desc()], expected_device=device, supported=True)
        with self.assertRaises(ValueError):
            model.set_access(state, 0, 8, [desc(), desc(0, 3)], expected_device=0, supported=True)
        self.assertEqual(state, [segment(0, 8)])

    def test_selects_target_from_multiple_devices_and_validates_all(self):
        state = [segment(0, 8)]
        entries = [desc(1, 1), desc(2, 0)]
        result = model.set_access(state, 3, 1, entries, expected_device=2, supported=True)
        self.assertEqual(result, {
            "ok": True, "error_code": 0, "effective_flags": 0, "reason": "ok",
            "mappings": [segment(0, 3), segment(3, 1, access=0), segment(4, 4)],
        })
        with self.assertRaises(ValueError):
            model.set_access(state, 0, 8, [desc(2), desc(1, 2)], expected_device=2, supported=True)
        self.assertEqual(state, [segment(0, 8)])

    def test_seamless_span_splits_ends_and_merges_only_same_handle(self):
        state = [
            segment(8, 4, "b"), segment(4, 4, "a", 0),
            segment(0, 4), segment(16, 2, "c", 0),
        ]
        before = deepcopy(state)
        result = model.set_access(state, 2, 8, [desc()], expected_device=0, supported=True)
        self.assertEqual(result["effective_flags"], 1)
        self.assertEqual(result["mappings"], [
            segment(0, 2), segment(2, 6, "a", 1), segment(8, 2, "b", 1),
            segment(10, 2, "b"), segment(16, 2, "c", 0),
        ])
        self.assertEqual(state, before)

    def test_restore_readwrite_coalesces_three_segments(self):
        state = model.map_range([], 0, 8, 8, "a")["mappings"]
        split = model.set_access(state, 1, 5, [desc()], expected_device=0, supported=True)
        restored = model.set_access(
            split["mappings"], 1, 5, [desc(0, 3)], expected_device=0, supported=True,
        )
        self.assertEqual(restored["mappings"], [segment(0, 8)])
        self.assertEqual(split["mappings"], [
            segment(0, 1), segment(1, 5, access=1), segment(6, 2),
        ])

    def test_hole_or_missing_endpoint_fails_atomically_in_both_modes(self):
        state = [segment(1, 4), segment(6, 4, "b", 0)]
        before = deepcopy(state)
        for supported in (False, True):
            for base, size in ((0, 2), (2, 6), (5, 1), (9, 2)):
                with self.subTest(supported=supported, base=base, size=size):
                    with self.assertRaises(ValueError):
                        model.set_access(
                            state, base, size, [desc()], expected_device=0, supported=supported,
                        )
                    self.assertEqual(state, before)
            with self.assertRaises(ValueError):
                model.set_access([], 0, 1, [desc()], expected_device=0, supported=supported)

    def test_optional_page_alignment(self):
        state = [segment(0, 8192)]
        for base, size, alignment in (
            (1, 4096, 4096), (4096, 4095, 4096), (0, 1, 0),
            (0, 1, -1), (0, 1, True), (0, 1, 1.0),
        ):
            for supported in (False, True):
                with self.subTest(args=(base, size, alignment, supported)), self.assertRaises(ValueError):
                    model.set_access(
                        state, base, size, [desc()], expected_device=0,
                        supported=supported, page_alignment=alignment,
                    )
        result = model.set_access(
            state, 4096, 4096, [desc()], expected_device=0, supported=True, page_alignment=4096,
        )
        self.assertEqual(result["mappings"], [segment(0, 4096), segment(4096, 4096, access=1)])

    def test_results_are_independent_including_untouched_mappings(self):
        state = [segment(0, 4), segment(4, 4, "b")]
        before = deepcopy(state)
        for result in (
            model.map_range(state, 8, 4, 4, "c"),
            model.unmap_range(state, 5, 1),
            model.set_access(state, 4, 4, [desc()]),
            model.set_access(state, 4, 4, [desc()], expected_device=0, supported=True),
        ):
            self.assertIsNot(result["mappings"], state)
            result["mappings"][0]["access"] = 0
            result["mappings"].clear()
            self.assertEqual(state, before)


class TestAccessBoundaries(unittest.TestCase):
    def test_invalid_device_also_reports_mismatch_with_valid_target(self):
        errors = model.validate_access_desc([desc(-1)], expected_device=0)
        self.assertIn("invalid device", " ".join(errors))
        self.assertIn("device_mismatch", " ".join(errors))

    def test_mismatch_requires_a_supplied_device_and_valid_target(self):
        for entry, target in (({"flags": 1}, 0), (desc(1), -1), (desc(2), False)):
            with self.subTest(entry=entry, target=target):
                errors = model.validate_access_desc([entry], expected_device=target)
                self.assertTrue(errors)
                self.assertFalse(any("device_mismatch" in error for error in errors))

    def test_partial_unmap_keeps_changed_permissions_on_both_sides(self):
        page = PAGE_SIZE
        for flags in (0, 1, 3):
            with self.subTest(flags=flags):
                original = 0 if flags == 3 else 3
                state = [segment(0, 7 * page, "chunk", original)]
                protected = model.set_access(
                    state, page, 5 * page, [desc(0, flags)], expected_device=0,
                    supported=True, page_alignment=page,
                )["mappings"]
                before = deepcopy(protected)
                remaining = model.unmap_range(protected, 3 * page, page)["mappings"]
                self.assertEqual(remaining, [
                    segment(0, page, "chunk", original),
                    segment(page, 2 * page, "chunk", flags),
                    segment(4 * page, 2 * page, "chunk", flags),
                    segment(6 * page, page, "chunk", original),
                ])
                self.assertEqual(protected, before)

    def test_target_flags_are_independent_of_descriptor_order(self):
        permissions = {0: 1, 2: 3, 7: 0}
        entries = [desc(device, flags) for device, flags in permissions.items()]
        state = [segment(0, PAGE_SIZE), segment(PAGE_SIZE, PAGE_SIZE, "b", 0)]
        for order in permutations(entries):
            for device, flags in permissions.items():
                with self.subTest(order=order, device=device):
                    result = model.set_access(
                        state, 0, 2 * PAGE_SIZE, list(order), expected_device=device,
                        supported=True, page_alignment=PAGE_SIZE,
                    )
                    self.assertTrue(result["ok"])
                    self.assertEqual(result["effective_flags"], flags)
                    self.assertEqual(result["mappings"], [
                        segment(0, PAGE_SIZE, "a", flags),
                        segment(PAGE_SIZE, PAGE_SIZE, "b", flags),
                    ])

    def test_page_alignment_requires_a_positive_integer_in_both_modes(self):
        state = [segment(0, PAGE_SIZE)]
        for alignment in (0, -1, -4096, False, True, 0.5, 4096.0, "4096", None):
            for supported in (False, True):
                with self.subTest(alignment=alignment, supported=supported):
                    with self.assertRaises(ValueError):
                        model.set_access(
                            state, 0, PAGE_SIZE, [desc()], expected_device=0,
                            supported=supported, page_alignment=alignment,
                        )
                    self.assertEqual(state, [segment(0, PAGE_SIZE)])


class TestPageSequences(unittest.TestCase):
    def assert_page_layout(self, mappings, covered, by_page, context):
        actual = {}
        previous_end = 0
        previous_attributes = None
        for mapping in mappings:
            start, size = mapping["start"], mapping["size"]
            attributes = (mapping["handle"], mapping["access"])
            self.assertGreater(size, 0, context)
            self.assertEqual(start % PAGE_SIZE, 0, context)
            self.assertEqual(size % PAGE_SIZE, 0, context)
            self.assertGreaterEqual(start, previous_end, context)
            if start == previous_end:
                self.assertNotEqual(attributes, previous_attributes, context)
            previous_end = start + size
            previous_attributes = attributes
            for page in range(start // PAGE_SIZE, previous_end // PAGE_SIZE):
                actual[page] = attributes
        self.assertEqual(set(actual), covered, context)
        self.assertEqual(actual, by_page, context)

    def test_random_map_unmap_and_access_against_page_sets(self):
        rng = random.Random(20270102)
        arena = set(range(32))
        covered = set()
        by_page = {}
        state = []
        exercised = set()
        for step in range(1000):
            actions = ["unmap", "set_access"] if covered else []
            if covered != arena:
                actions.append("map")
            action = rng.choice(actions)
            exercised.add(action)

            # Choose a legal window using only the reference pages. An unmap
            # must stop at a change of handle or permission, even without a gap.
            candidates = arena - covered if action == "map" else covered
            first = rng.choice(sorted(candidates))
            limit = first + 1
            while limit in candidates:
                if action == "unmap" and by_page[limit] != by_page[first]:
                    break
                limit += 1
            stop = rng.randint(first + 1, limit)
            pages = set(range(first, stop))
            base, size = first * PAGE_SIZE, (stop - first) * PAGE_SIZE
            context = f"step {step}, {action} on pages [{first}, {stop})"
            before = deepcopy(state)
            if action == "map":
                handle = rng.choice(("a", "b", "c"))
                writable = rng.choice((False, True))
                result = model.map_range(state, base, size, PAGE_SIZE, handle, writable)
                covered |= pages
                for page in pages:
                    by_page[page] = (handle, 3 if writable else 0)
            elif action == "unmap":
                result = model.unmap_range(state, base, size)
                covered -= pages
                for page in pages:
                    del by_page[page]
            else:
                flags = rng.choice((0, 1, 3))
                result = model.set_access(
                    state, base, size, [desc(0, flags)], expected_device=0,
                    supported=True, page_alignment=PAGE_SIZE,
                )
                self.assertTrue(result["ok"], context)
                self.assertEqual(result["error_code"], 0, context)
                self.assertEqual(result["effective_flags"], flags, context)
                for page in pages:
                    by_page[page] = (by_page[page][0], flags)

            self.assertEqual(state, before, context)
            state = result["mappings"]
            self.assert_page_layout(state, covered, by_page, context)
        self.assertEqual(exercised, {"map", "unmap", "set_access"})


if __name__ == "__main__":
    unittest.main()
