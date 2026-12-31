"""CPU-only checks for the raw weight bit layout and group boundaries."""

import importlib.util
import random
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/qweight_layout.py"
spec = importlib.util.spec_from_file_location(
    "_runtime_reliability_qweight_layout", TARGET
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class NibbleTests(unittest.TestCase):
    def test_little_nibble_first(self):
        values = [0x1, 0x2, 0xA, 0xF]
        packed = mod.pack_uint4(iter(values))
        self.assertIsInstance(packed, bytes)
        self.assertEqual(packed, bytes([0x21, 0xFA]))
        self.assertEqual(mod.unpack_uint4(b"\x21\xfa", 4), values)

    def test_odd_tail_and_empty_input(self):
        self.assertEqual(mod.pack_uint4([0x3]), bytes([0x03]))
        self.assertEqual(mod.unpack_uint4(b"\x03", 1), [3])
        self.assertEqual(mod.pack_uint4([15, 8, 0]), b"\x8f\x00")
        self.assertEqual(mod.unpack_uint4(b"\x8f\x00", 3), [15, 8, 0])
        self.assertEqual(mod.pack_uint4([]), b"")
        self.assertEqual(mod.unpack_uint4(b"", 0), [])

    def test_invalid_uint4_elements(self):
        for value in (-1, 16):
            with self.subTest(value=value), self.assertRaises(ValueError):
                mod.pack_uint4([3, value])
        for value in (True, False, 2.0, "4"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                mod.pack_uint4([value])

    def test_exact_byte_count(self):
        with self.assertRaises(ValueError):
            mod.unpack_uint4(b"\x21\xfa", 5)
        with self.assertRaises(ValueError):
            mod.unpack_uint4(b"\x21\xfa", 2)
        with self.assertRaises(ValueError):
            mod.unpack_uint4(b"\x00", 0)
        for count in (-1, False, True, 2.0):
            with self.subTest(count=count), self.assertRaises(ValueError):
                mod.unpack_uint4(b"\x01", count)
        with self.assertRaises(TypeError):
            mod.unpack_uint4("a", 2)

    def test_twos_complement_mapping(self):
        for signed, raw in ((-8, 8), (-1, 15), (0, 0), (7, 7)):
            with self.subTest(signed=signed):
                self.assertEqual(mod.int4_to_uint4(signed), raw)
                self.assertEqual(mod.uint4_to_int4(raw), signed)
        for signed in range(-8, 8):
            self.assertEqual(mod.uint4_to_int4(mod.int4_to_uint4(signed)), signed)
        for raw in range(16):
            self.assertEqual(mod.int4_to_uint4(mod.uint4_to_int4(raw)), raw)

    def test_invalid_conversions(self):
        for signed in (-9, 8, True, 3.0):
            with self.subTest(signed=signed), self.assertRaises(ValueError):
                mod.int4_to_uint4(signed)
        for raw in (-1, 16, False, 4.0):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                mod.uint4_to_int4(raw)


class InterleavedWordTests(unittest.TestCase):
    def test_default_slot_order(self):
        self.assertEqual(sorted(mod.INTERLEAVE_ORDER), list(range(8)))
        self.assertEqual(mod.INTERLEAVE_ORDER, (0, 4, 1, 5, 2, 6, 3, 7))
        values = list(range(8))
        expected = (
            0 | (4 << 4) | (1 << 8) | (5 << 12)
            | (2 << 16) | (6 << 20) | (3 << 24) | (7 << 28)
        )
        self.assertEqual(mod.pack_int32_interleaved(values), expected)
        self.assertEqual(mod.unpack_int32_interleaved(0x73625140), values)

    def test_unsigned_high_bit(self):
        values = [8, 10, 12, 14, 9, 11, 13, 15]
        self.assertEqual(mod.unpack_int32_interleaved(0xFEDCBA98), values)
        word = mod.pack_int32_interleaved(values)
        self.assertGreaterEqual(word, 0)
        self.assertLessEqual(word, 0xFFFFFFFF)
        self.assertEqual(word, 0xFEDCBA98)
        self.assertEqual(mod.unpack_int32_interleaved(word), values)
        self.assertEqual(mod.pack_int32_interleaved([15] * 8), 0xFFFFFFFF)

    def test_custom_order_direction(self):
        order = (1, 2, 3, 4, 5, 6, 7, 0)
        values = [8, 2, 1, 6, 14, 10, 9, 0]
        self.assertEqual(mod.pack_int32_interleaved(values, order), 0x809AE612)
        self.assertEqual(mod.unpack_int32_interleaved(0x809AE612, order), values)

    def test_random_round_trips(self):
        rng = random.Random(314159)
        for _ in range(200):
            values = [rng.randrange(16) for _ in range(8)]
            word = mod.pack_int32_interleaved(values)
            self.assertEqual(mod.unpack_int32_interleaved(word), values)

    def test_invalid_values_and_words(self):
        for size in (0, 7, 9):
            with self.subTest(size=size), self.assertRaises(ValueError):
                mod.pack_int32_interleaved([0] * size)
        for value in (-1, 16, True, 3.0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                mod.pack_int32_interleaved([0] * 7 + [value])
        for word in (-1, 2**32, False, 0.0):
            with self.subTest(word=word), self.assertRaises(ValueError):
                mod.unpack_int32_interleaved(word)

    def test_invalid_orders(self):
        for order in (
            tuple(range(7)),
            (0, 1, 2, 3, 4, 5, 6, 6),
            (0, 1, 2, 3, 4, 5, 6, 8),
            (0, True, 2, 3, 4, 5, 6, 7),
            (0, 1, 2, 3, 4, 5, 6, 7.0),
        ):
            with self.subTest(order=order):
                with self.assertRaises(ValueError):
                    mod.pack_int32_interleaved(list(range(8)), order)
                with self.assertRaises(ValueError):
                    mod.unpack_int32_interleaved(0, order)


class InterleavedMatrixTests(unittest.TestCase):
    def test_three_rows_with_partial_second_word(self):
        rows = [[(11 * r + c) % 16 for c in range(11)] for r in range(3)]
        original = [row.copy() for row in rows]
        packed = mod.pack_matrix_uint4_interleaved(rows, pad_value=0xD)
        self.assertEqual(rows, original)
        self.assertEqual([len(row) for row in packed], [2, 2, 2])
        self.assertEqual(packed[0], [0x73625140, 0xDDDAD9D8])
        restored = mod.unpack_matrix_uint4_interleaved(
            packed, orig_cols=11, drop_padding=True
        )
        self.assertEqual(restored, original)
        padded = mod.unpack_matrix_uint4_interleaved(
            packed, orig_cols=11, drop_padding=False
        )
        self.assertEqual(len(padded), 3)
        for i, row in enumerate(padded):
            self.assertEqual(len(row), 16)
            self.assertEqual(row[:11], original[i])
            self.assertEqual(row[11:], [0xD] * 5)
        for drop in (True, False):
            with self.subTest(drop=drop), self.assertRaises(ValueError):
                mod.unpack_matrix_uint4_interleaved(
                    packed, orig_cols=17, drop_padding=drop
                )

    def test_order_sets_group_width(self):
        order = (2, 0, 3, 1)
        rows = [[1, 2, 3, 4, 5]]
        packed = mod.pack_matrix_uint4_interleaved(rows, order=order, pad_value=6)
        self.assertEqual(packed, [[0x2413, 0x6656]])
        restored = mod.unpack_matrix_uint4_interleaved(packed, 5, order=order)
        self.assertEqual(restored, rows)
        with self.assertRaises(ValueError):
            mod.unpack_matrix_uint4_interleaved([[0x10000]], 4, order=order)

    def test_empty_shapes_and_exact_width(self):
        self.assertEqual(mod.pack_matrix_uint4_interleaved([]), [])
        self.assertEqual(mod.unpack_matrix_uint4_interleaved([], 0), [])
        self.assertEqual(mod.pack_matrix_uint4_interleaved([[], []]), [[], []])
        self.assertEqual(mod.unpack_matrix_uint4_interleaved([[], []], 0), [[], []])
        packed = mod.pack_matrix_uint4_interleaved([list(range(8))])
        self.assertEqual(packed, [[0x73625140]])
        self.assertEqual(mod.pack_matrix_uint4_interleaved([[3]]), [[3]])

    def test_invalid_shapes_and_elements(self):
        with self.assertRaises(ValueError):
            mod.pack_matrix_uint4_interleaved([[1, 2], [3]])
        with self.assertRaises(ValueError):
            mod.unpack_matrix_uint4_interleaved([[1], [2, 3]], 8)
        with self.assertRaises(ValueError):
            mod.pack_matrix_uint4_interleaved([[0] * 8 + [16]])
        with self.assertRaises(ValueError):
            mod.unpack_matrix_uint4_interleaved([[0, -1]], 8)
        with self.assertRaises(TypeError):
            mod.pack_matrix_uint4_interleaved([1, 2])

    def test_invalid_options(self):
        for order in ((), (0, 0), (1, 2), tuple(range(9))):
            with self.subTest(order=order):
                with self.assertRaises(ValueError):
                    mod.pack_matrix_uint4_interleaved([], order=order)
                with self.assertRaises(ValueError):
                    mod.unpack_matrix_uint4_interleaved([], 0, order=order)
        for pad in (-1, 16, False, 2.5):
            with self.subTest(pad=pad), self.assertRaises(ValueError):
                mod.pack_matrix_uint4_interleaved([[0] * 8], pad_value=pad)
        for cols in (-1, True, 1.0):
            with self.subTest(cols=cols), self.assertRaises(ValueError):
                mod.unpack_matrix_uint4_interleaved([[0]], cols)
        with self.assertRaises(TypeError):
            mod.unpack_matrix_uint4_interleaved([[0]], 1, drop_padding=1)


class GroupTests(unittest.TestCase):
    def test_partial_and_exact_offsets(self):
        partial = mod.build_group_offsets(20, 8)
        self.assertEqual(partial, [0, 8, 16, 20])
        self.assertEqual(len(partial), 4)
        self.assertEqual(partial[0], 0)
        self.assertEqual(partial[-1], 20)
        exact = mod.build_group_offsets(16, 8)
        self.assertEqual(exact, [0, 8, 16])
        self.assertEqual(len(exact), 3)
        self.assertEqual(mod.build_group_offsets(0, 8), [0])
        self.assertEqual(mod.build_group_offsets(3, 8), [0, 3])

    def test_group_boundaries(self):
        self.assertEqual(mod.group_index(0, 8), 0)
        self.assertEqual(mod.group_index(7, 8), 0)
        self.assertEqual(mod.group_index(8, 8), 1)
        self.assertEqual(mod.group_index(19, 8), 2)
        self.assertEqual(mod.group_index(15, 5), 3)

    def test_invalid_group_inputs(self):
        for k in (-1, False, 8.0):
            with self.subTest(k=k):
                with self.assertRaises(ValueError):
                    mod.group_index(k, 8)
                with self.assertRaises(ValueError):
                    mod.build_group_offsets(k, 8)
        for size in (0, -1, True, 2.5):
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    mod.group_index(0, size)
                with self.assertRaises(ValueError):
                    mod.build_group_offsets(0, size)


class MatrixBoundaryTests(unittest.TestCase):
    def test_reverse_and_asymmetric_orders(self):
        rows = [list(range(11)), list(range(15, 4, -1))]
        # Check both words independently so matching pack/unpack errors cannot cancel.
        for order, expected in (
            ((7, 6, 5, 4, 3, 2, 1, 0), [0x01234567, 0x89AFFFFF]),
            ((2, 5, 0, 7, 1, 4, 6, 3), [0x36417052, 0xFFF9F8FA]),
        ):
            with self.subTest(order=order):
                packed = mod.pack_matrix_uint4_interleaved(
                    rows, order=order, pad_value=15
                )
                self.assertEqual(packed[0], expected)
                restored = mod.unpack_matrix_uint4_interleaved(packed, 11, order=order)
                self.assertEqual(restored, rows)

    def test_duplicate_and_out_of_range_indices(self):
        for order in (
            (0, 4, 1, 5, 2, 6, 3, 3),
            (0, 4, 1, 5, 2, 6, 3, 8),
            (-1, 4, 1, 5, 2, 6, 3, 7),
        ):
            with self.subTest(order=order):
                with self.assertRaises(ValueError):
                    mod.pack_matrix_uint4_interleaved([list(range(8))], order=order)
                with self.assertRaises(ValueError):
                    mod.unpack_matrix_uint4_interleaved([[0x73625140]], 8, order=order)

    def test_uniform_matrix_word_extremes(self):
        for value, word in ((0, 0x0), (15, 0xFFFFFFFF)):
            with self.subTest(value=value):
                rows = [[value] * 16 for _ in range(3)]
                packed = mod.pack_matrix_uint4_interleaved(rows)
                self.assertEqual(packed, [[word, word] for _ in range(3)])
                self.assertEqual(mod.unpack_matrix_uint4_interleaved(packed, 16), rows)

    def test_single_column(self):
        rows = [[v] for v in range(16)]
        packed = mod.pack_matrix_uint4_interleaved(rows, pad_value=0xA)
        self.assertEqual(packed, [[0xAAAAAAA0 | v] for v in range(16)])
        self.assertEqual(mod.unpack_matrix_uint4_interleaved(packed, 1), rows)
        padded = mod.unpack_matrix_uint4_interleaved(packed, 1, drop_padding=False)
        self.assertEqual(padded, [[v] + [0xA] * 7 for v in range(16)])

    def test_random_matrix_round_trips(self):
        rng = random.Random(2027)
        for case in range(50):
            nrows = rng.randint(1, 16)
            # Cycle through all eight remainders, including exact word boundaries.
            cols = 8 * rng.randint(1, 32) + case % 8
            pad = rng.randrange(16)
            with self.subTest(case=case, rows=nrows, cols=cols, pad=pad):
                rows = [
                    [rng.randrange(16) for _ in range(cols)] for _ in range(nrows)
                ]
                expected = [row + [pad] * (-cols % 8) for row in rows]
                packed = mod.pack_matrix_uint4_interleaved(rows, pad_value=pad)
                words_per_row = (cols + 7) // 8
                self.assertEqual([len(row) for row in packed], [words_per_row] * nrows)
                restored = mod.unpack_matrix_uint4_interleaved(packed, cols)
                self.assertEqual(restored, rows)
                padded = mod.unpack_matrix_uint4_interleaved(
                    packed, cols, drop_padding=False
                )
                self.assertEqual(padded, expected)


if __name__ == "__main__":
    unittest.main()
