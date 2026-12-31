"""CPU-only checks for the SLM bank model and stride ranking."""

import importlib.util
import sys
import unittest
from math import gcd
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/slm_bank_conflict.py"
spec = importlib.util.spec_from_file_location("_reliability_slm_bank_conflict", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class BankGeometryTests(unittest.TestCase):
    def test_defaults_and_supported_widths(self):
        self.assertEqual(mod.DEFAULT_BANKS, 32)
        self.assertEqual(mod.DEFAULT_WORD_BYTES, 4)
        self.assertEqual(mod.DEFAULT_SUBGROUP, 32)
        self.assertEqual(mod.validate_params(), (32, 4, 32))
        for width in (1, 2, 4, 8, 16, 64):
            with self.subTest(width=width):
                self.assertEqual(mod.validate_params(7, width, 1024), (7, width, 1024))

    def test_invalid_geometry(self):
        for name in ("num_banks", "bank_width_bytes", "subgroup_size"):
            for value in (0, -1, True, 2.0):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        mod.validate_params(**{name: value})
        with self.assertRaisesRegex(ValueError, "power of two"):
            mod.validate_params(bank_width_bytes=3)
        with self.assertRaisesRegex(ValueError, "subgroup_size"):
            mod.validate_params(subgroup_size=1025)

    def test_bank_indices_wrap_and_floor(self):
        self.assertEqual(mod.lane_bank_indices([0, 4, 8, 128]), [0, 1, 2, 0])
        self.assertEqual(mod.lane_bank_indices([1, 3, 7, 127, 129]), [0, 0, 1, 31, 0])
        self.assertEqual(mod.lane_bank_indices([]), [])
        self.assertEqual(
            mod.lane_bank_indices([7, 8, 23, 24], num_banks=3, bank_width_bytes=8),
            [0, 1, 2, 0],
        )
        with self.assertRaises(ValueError):
            mod.lane_bank_indices([], num_banks=0)

    def test_invalid_offsets(self):
        for offset, error in ((-1, ValueError), (True, TypeError), (0.0, TypeError)):
            with self.subTest(offset=offset):
                with self.assertRaises(error):
                    mod.lane_bank_indices([offset])
                with self.assertRaises(error):
                    mod.analyze_access([offset], subgroup_size=1)

    def test_offsets_require_a_lane_sequence(self):
        for offsets in ({0, 4}, {0: 4, 1: 8}, "04"):
            with self.subTest(offsets=offsets):
                with self.assertRaisesRegex(TypeError, "byte_offsets"):
                    mod.lane_bank_indices(offsets)
                with self.assertRaisesRegex(TypeError, "byte_offsets"):
                    mod.analyze_access(offsets, subgroup_size=2)
        self.assertEqual(mod.lane_bank_indices(range(0, 16, 4)), [0, 1, 2, 3])


class AccessTests(unittest.TestCase):
    def test_requires_one_complete_subgroup_and_positive_access_size(self):
        for n in (0, 31, 33):
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, "byte_offsets"):
                mod.analyze_access([0] * n)
        for size in (0, -1, True, 4.0):
            with self.subTest(size=size):
                with self.assertRaisesRegex(ValueError, "access_bytes"):
                    mod.analyze_access([0] * 32, access_bytes_per_lane=size)
        with self.assertRaisesRegex(ValueError, "subgroup_size"):
            mod.analyze_access([], subgroup_size=0)

    def test_contiguous_words(self):
        report = mod.analyze_access([4 * lane for lane in range(32)])
        self.assertEqual(report["conflict_degree"], 1)
        self.assertEqual(report["max_lanes_sharing_bank"], 1)
        self.assertIs(report["broadcast_detected"], False)
        self.assertEqual(report["bank_multiplicity"], dict.fromkeys(range(32), 1))
        self.assertEqual(report["num_banks"], 32)
        self.assertEqual(report["access_bytes_per_lane"], 4)
        self.assertIs(report["is_model_estimate"], True)

    def test_full_broadcast(self):
        report = mod.analyze_access([64] * 32)
        self.assertEqual(report["conflict_degree"], 1)
        self.assertEqual(report["max_lanes_sharing_bank"], 32)
        self.assertIs(report["broadcast_detected"], True)
        self.assertEqual(report["bank_multiplicity"], {16: 1})

    def test_distinct_addresses_in_one_bank(self):
        report = mod.analyze_access([32 * 4 * lane for lane in range(32)])
        self.assertEqual(report["conflict_degree"], 32)
        self.assertEqual(report["max_lanes_sharing_bank"], 32)
        self.assertIs(report["broadcast_detected"], False)
        self.assertEqual(report["bank_multiplicity"], {0: 32})

    def test_two_broadcast_groups_in_one_bank(self):
        report = mod.analyze_access([0] * 16 + [128] * 16)
        self.assertEqual(report["conflict_degree"], 2)
        self.assertEqual(report["max_lanes_sharing_bank"], 32)
        self.assertIs(report["broadcast_detected"], True)
        self.assertEqual(report["bank_multiplicity"], {0: 2})

    def test_broadcast_flag_compares_global_maxima(self):
        # A broadcast on bank 0 leaves the maximum of two on bank 1 intact.
        report = mod.analyze_access([0, 0, 4, 132], subgroup_size=4)
        self.assertEqual(report["bank_multiplicity"], {0: 1, 1: 2})
        self.assertEqual(report["max_lanes_sharing_bank"], 2)
        self.assertEqual(report["conflict_degree"], 2)
        self.assertIs(report["broadcast_detected"], False)

    def test_contiguous_vectors(self):
        for size, degree in ((8, 2), (16, 4)):
            with self.subTest(size=size):
                report = mod.analyze_access(
                    [size * lane for lane in range(32)], access_bytes_per_lane=size
                )
                self.assertEqual(report["access_bytes_per_lane"], size)
                self.assertEqual(report["conflict_degree"], degree)
                self.assertEqual(report["max_lanes_sharing_bank"], degree)
                self.assertEqual(
                    report["bank_multiplicity"], dict.fromkeys(range(32), degree)
                )
                self.assertIs(report["broadcast_detected"], False)

    def test_unaligned_access_crosses_bank_boundary(self):
        # The read starting at 23 spans banks 2 and 0. Starts 0 and 1
        # occupy the same word but contribute two distinct address groups.
        report = mod.analyze_access(
            [23, 23, 0, 1],
            num_banks=3,
            bank_width_bytes=8,
            subgroup_size=4,
            access_bytes_per_lane=2,
        )
        self.assertEqual(list(report["bank_multiplicity"].items()), [(0, 3), (2, 1)])
        self.assertEqual(report["conflict_degree"], 3)
        self.assertEqual(report["max_lanes_sharing_bank"], 4)
        self.assertIs(report["broadcast_detected"], True)

    def test_one_lane_counts_once_on_repeated_bank_visits(self):
        report = mod.analyze_access(
            [0, 8, 8], num_banks=2, subgroup_size=3, access_bytes_per_lane=24
        )
        self.assertEqual(report["bank_multiplicity"], {0: 2, 1: 2})
        self.assertEqual(report["max_lanes_sharing_bank"], 3)
        self.assertEqual(report["conflict_degree"], 2)


class TileTests(unittest.TestCase):
    def test_one_column_of_padding_removes_conflicts(self):
        plain = mod.analyze_2d_tile_access(
            32, 32, row_stride_elems=32, lane_access_pattern="column_stride"
        )
        padded = mod.analyze_2d_tile_access(
            32, 32, row_stride_elems=33, lane_access_pattern="column_stride"
        )
        self.assertEqual(plain["conflict_degree"], 32)
        self.assertEqual(padded["conflict_degree"], 1)
        self.assertEqual(padded["bank_multiplicity"], dict.fromkeys(range(32), 1))
        self.assertEqual(padded["pattern"], "column_stride")
        self.assertEqual(padded["row_stride_elems"], 33)
        self.assertEqual(padded["elem_bytes"], 4)
        self.assertIs(plain["is_model_estimate"], True)
        self.assertIs(padded["is_model_estimate"], True)

    def test_contiguous_row_uses_element_width_and_subgroup_size(self):
        report = mod.analyze_2d_tile_access(
            1, 8, row_stride_elems=16, elem_bytes=8, subgroup_size=8, num_banks=8
        )
        self.assertEqual(report["pattern"], "row_contiguous_32")
        self.assertEqual(report["conflict_degree"], 2)
        self.assertEqual(report["access_bytes_per_lane"], 8)
        self.assertEqual(report["bank_multiplicity"], dict.fromkeys(range(8), 2))

    def test_invalid_layout(self):
        valid = dict(rows=32, cols=32, row_stride_elems=32)
        for changes in (
            {"row_stride_elems": 16},
            {"row_stride_elems": 32.0},
            {"lane_access_pattern": "diagonal"},
            {"rows": True},
            {"cols": 0},
            {"elem_bytes": -4},
            {"subgroup_size": 1025},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                mod.analyze_2d_tile_access(**(valid | changes))

    def test_padding_ranks_by_degree_then_pad(self):
        report = mod.evaluate_padding_strides(32, [0, 1, 2, 3], pattern="column_stride")
        self.assertEqual(report["best"]["pad"], 1)
        self.assertEqual(report["best"], report["results"][0])
        self.assertEqual(
            report["results"],
            [
                {"pad": 1, "row_stride": 33, "conflict_degree": 1},
                {"pad": 3, "row_stride": 35, "conflict_degree": 1},
                {"pad": 2, "row_stride": 34, "conflict_degree": 2},
                {"pad": 0, "row_stride": 32, "conflict_degree": 32},
            ],
        )
        self.assertIs(report["is_model_estimate"], True)

    def test_padding_deduplicates_one_pass_iterable(self):
        report = mod.evaluate_padding_strides(
            8,
            iter([2, 1, 2, 1]),
            pattern="row_contiguous_32",
            elem_bytes=8,
            subgroup_size=8,
            num_banks=8,
        )
        self.assertEqual(
            report["results"],
            [
                {"pad": 1, "row_stride": 9, "conflict_degree": 2},
                {"pad": 2, "row_stride": 10, "conflict_degree": 2},
            ],
        )
        self.assertEqual(report["best"]["pad"], 1)

    def test_empty_candidates(self):
        report = mod.evaluate_padding_strides(32, [])
        self.assertIsNone(report["best"])
        self.assertEqual(report["results"], [])
        self.assertIs(report["is_model_estimate"], True)

    def test_invalid_padding_and_empty_search_parameters(self):
        for pad in (-1, True, 1.0):
            # True and 1.0 compare equal to the already visited integer 1.
            with self.subTest(pad=pad), self.assertRaises(ValueError):
                mod.evaluate_padding_strides(32, [1, pad])
        with self.assertRaises(ValueError):
            mod.evaluate_padding_strides(0, [])
        with self.assertRaises(ValueError):
            mod.evaluate_padding_strides(32, [], pattern="diagonal")
        with self.assertRaises(ValueError):
            mod.evaluate_padding_strides(32, [], num_banks=0)


class BankBoundaryTests(unittest.TestCase):
    def test_column_strides_16_and_17_with_sixteen_banks(self):
        for lanes, padded_degree in ((16, 1), (32, 2)):
            with self.subTest(lanes=lanes):
                params = dict(
                    rows=lanes,
                    cols=16,
                    lane_access_pattern="column_stride",
                    num_banks=16,
                    subgroup_size=lanes,
                )
                plain = mod.analyze_2d_tile_access(row_stride_elems=16, **params)
                padded = mod.analyze_2d_tile_access(row_stride_elems=17, **params)
                self.assertEqual(plain["conflict_degree"], lanes)
                self.assertEqual(plain["bank_multiplicity"], {0: lanes})
                self.assertEqual(padded["conflict_degree"], padded_degree)
                self.assertEqual(
                    padded["bank_multiplicity"], dict.fromkeys(range(16), padded_degree)
                )

    def test_element_width_matches_explicit_column_access(self):
        for size, degree in ((2, 1), (8, 2), (16, 4)):
            with self.subTest(elem_bytes=size):
                tile = mod.analyze_2d_tile_access(
                    32,
                    32,
                    row_stride_elems=33,
                    lane_access_pattern="column_stride",
                    elem_bytes=size,
                )
                direct = mod.analyze_access(
                    [lane * 33 * size for lane in range(32)], access_bytes_per_lane=size
                )
                self.assertEqual(tile["conflict_degree"], degree)
                self.assertEqual(tile["access_bytes_per_lane"], size)
                self.assertEqual(tile["bank_multiplicity"], direct["bank_multiplicity"])
                self.assertEqual(tile["conflict_degree"], direct["conflict_degree"])

    def test_aligned_single_word_strides_match_gcd(self):
        # Each positive stride gives distinct addresses, and the bank cycle
        # B / gcd(stride, B) divides the 32 lanes in all 20 cases.
        for banks, width in ((4, 1), (8, 2), (16, 4), (32, 8)):
            for stride in (1, 2, 8, 32, 33):
                with self.subTest(banks=banks, width=width, stride=stride):
                    offsets = [lane * stride * width for lane in range(32)]
                    report = mod.analyze_access(
                        offsets,
                        num_banks=banks,
                        bank_width_bytes=width,
                        access_bytes_per_lane=width,
                    )
                    expected = 32 * gcd(stride, banks) // banks
                    self.assertEqual(report["conflict_degree"], expected)
                    self.assertEqual(report["max_lanes_sharing_bank"], expected)
                    self.assertIs(report["broadcast_detected"], False)

    def test_unaligned_ranges_require_one_complete_subgroup(self):
        # Every four-byte read straddles two banks, including bank 31 wrapping to 0.
        for shift in (1, 2, 3):
            with self.subTest(shift=shift):
                offsets = range(shift, shift + 128, 4)
                self.assertEqual(mod.lane_bank_indices(offsets), list(range(32)))
                report = mod.analyze_access(offsets)
                self.assertEqual(
                    report["bank_multiplicity"], dict.fromkeys(range(32), 2)
                )
                self.assertEqual(report["conflict_degree"], 2)
                self.assertIs(report["broadcast_detected"], False)

        # A lazy range can represent more offsets than Python's len() can count.
        with self.assertRaisesRegex(ValueError, "byte_offsets"):
            mod.analyze_access(range(1, 1 << 100, 4))

    def test_repeated_padding_candidates_yield_unique_ranked_pads(self):
        candidates = [3, 0, 2, 1, 0, 1] * 1024
        report = mod.evaluate_padding_strides(32, candidates)
        pads = [item["pad"] for item in report["results"]]
        self.assertEqual(len(pads), len(set(pads)))
        self.assertEqual(set(pads), set(candidates))
        self.assertEqual(pads, [1, 3, 2, 0])
        self.assertEqual(report["best"]["pad"], 1)


if __name__ == "__main__":
    unittest.main()
