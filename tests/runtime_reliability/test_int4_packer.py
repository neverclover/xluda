"""CPU-only byte layout and group arithmetic checks for the INT4 packer."""

import importlib.util
import random
import sys
import time
import unittest
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    "_runtime_reliability_int4_packer",
    Path(__file__).resolve().parents[2] / "python/cuda_a770/_int4_packer.py",
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class NibbleLayoutTests(unittest.TestCase):
    def test_unsigned_known_bytes(self):
        values = [0, 1, 2, 15]
        # Low nibble first gives (1 << 4) | 0 = 0x10 and (15 << 4) | 2 = 0xF2.
        lo = bytes([0x10, 0xF2])
        hi = bytes([0x01, 0x2F])
        packed = mod.pack_u4(values, signed=False)
        self.assertIsInstance(packed, bytes)
        self.assertEqual(packed, lo)
        self.assertEqual(mod.unpack_u4(lo, signed=False), values)
        self.assertEqual(mod.pack_u4(values, signed=False, order="hi_first"), hi)
        self.assertEqual(mod.unpack_u4(hi, signed=False, order="hi_first"), values)

    def test_signed_twos_complement(self):
        values = [-8, -1, 0, 7]
        lo = bytes([0xF8, 0x70])
        hi = bytes([0x8F, 0x07])
        self.assertEqual(mod.pack_u4(values), lo)
        self.assertEqual(mod.unpack_u4(lo), values)
        self.assertEqual(mod.pack_u4(values, order="hi_first"), hi)
        self.assertEqual(mod.unpack_u4(hi, order="hi_first"), values)
        self.assertEqual(mod.unpack_u4(lo, signed=False), [8, 15, 0, 7])

    def test_odd_length_zero_fills_only_the_unused_nibble(self):
        values = [-1, 7, -8]
        lo = bytes([0x7F, 0x08])
        hi = bytes([0xF7, 0x80])
        self.assertEqual(mod.pack_u4(values), lo)
        self.assertEqual(mod.pack_u4(values, order="hi_first"), hi)
        self.assertEqual(mod.unpack_u4(lo, 3), values)
        self.assertEqual(mod.unpack_u4(hi, 3, order="hi_first"), values)
        self.assertEqual(mod.unpack_u4(lo), [-1, 7, -8, 0])
        self.assertEqual(mod.unpack_u4(hi, order="hi_first"), [-1, 7, -8, 0])
        self.assertEqual(mod.pack_u4([-1]), bytes([0x0F]))
        self.assertEqual(mod.pack_u4([-1], order="hi_first"), bytes([0xF0]))

    def test_prefix_excludes_nonzero_padding_and_trailing_bytes(self):
        data = bytes([0x21, 0xF3, 0x54])
        self.assertEqual(mod.unpack_u4(data, 0), [])
        self.assertEqual(mod.unpack_u4(data, 1), [1])
        self.assertEqual(mod.unpack_u4(data, 2), [1, 2])
        self.assertEqual(mod.unpack_u4(data, 3), [1, 2, 3])
        self.assertEqual(mod.unpack_u4(data, 3, order="hi_first"), [2, 1, -1])
        self.assertEqual(mod.unpack_u4(data, 6), [1, 2, 3, -1, 4, 5])
        self.assertEqual(mod.roundtrip_nibbles(data, 0), b"")
        self.assertEqual(mod.roundtrip_nibbles(data, 2), bytes([0x21]))
        self.assertEqual(mod.roundtrip_nibbles(data, 3), bytes([0x21, 0x03]))
        self.assertEqual(
            mod.roundtrip_nibbles(data, 3, order="hi_first"), bytes([0x21, 0xF0])
        )
        self.assertEqual(mod.roundtrip_nibbles(data, 6), data)

    def test_size_and_empty_streams(self):
        self.assertEqual(mod.packed_size(0), 0)
        self.assertEqual(mod.packed_size(1), 1)
        self.assertEqual(mod.packed_size(2), 1)
        self.assertEqual(mod.packed_size(3), 2)
        self.assertEqual(mod.packed_size(2**60 + 1), 2**59 + 1)
        self.assertEqual(mod.pack_u4([]), b"")
        self.assertEqual(mod.unpack_u4(b""), [])
        self.assertEqual(mod.unpack_u4(b"", 0), [])
        self.assertEqual(mod.roundtrip_nibbles(b"", 0), b"")

    def test_each_of_sixteen_positions_is_isolated(self):
        for pos in range(16):
            with self.subTest(pos=pos):
                values = [0] * 16
                values[pos] = 15
                lo = bytearray(8)
                hi = bytearray(8)
                lo[pos // 2] = 0xF0 if pos % 2 else 0x0F
                hi[pos // 2] = 0x0F if pos % 2 else 0xF0
                self.assertEqual(mod.pack_u4(values, signed=False), bytes(lo))
                self.assertEqual(mod.unpack_u4(lo, signed=False), values)
                self.assertEqual(
                    mod.pack_u4(values, signed=False, order="hi_first"), bytes(hi)
                )
                self.assertEqual(
                    mod.unpack_u4(hi, signed=False, order="hi_first"), values
                )

    def test_power_of_two_byte_probes(self):
        for bit in range(8):
            with self.subTest(bit=bit):
                data = bytes([1 << bit])
                pair = [0, 0]
                pair[bit // 4] = 2 ** (bit % 4)
                self.assertEqual(mod.unpack_u4(data, signed=False), pair)
                self.assertEqual(
                    mod.unpack_u4(data, signed=False, order="hi_first"), pair[::-1]
                )

    def test_all_byte_patterns_in_both_orders(self):
        data = bytes(range(256))
        # The two digits of each byte in base 16 give an independent oracle.
        signed_codes = [*range(8), *range(-8, 0)]
        for order in ("lo_first", "hi_first"):
            with self.subTest(order=order):
                codes = []
                for byte in data:
                    high, low = divmod(byte, 16)
                    codes.extend((low, high) if order == "lo_first" else (high, low))
                signed = [signed_codes[u] for u in codes]
                self.assertEqual(mod.unpack_u4(data, signed=False, order=order), codes)
                self.assertEqual(mod.unpack_u4(data, order=order), signed)
                self.assertEqual(mod.pack_u4(codes, signed=False, order=order), data)
                self.assertEqual(mod.pack_u4(signed, order=order), data)

    def test_bytearray_and_memoryviews_preserve_source(self):
        source = bytearray([0xF8, 0x21, 0x70, 0x43])
        view = memoryview(source)
        self.assertEqual(mod.unpack_u4(source, 3), [-8, -1, 1])
        self.assertEqual(mod.unpack_u4(view[::2]), [-8, -1, 0, 7])
        self.assertEqual(mod.unpack_u4(view.cast("b"), 2), [-8, -1])
        self.assertEqual(mod.unpack_u4(view.cast("c")[::2]), [-8, -1, 0, 7])
        self.assertEqual(mod.roundtrip_nibbles(view, 3), bytes([0xF8, 0x01]))
        self.assertEqual(source, bytearray([0xF8, 0x21, 0x70, 0x43]))

    def test_strided_view_prefix_uses_raw_bytes(self):
        source = bytes([0x21, 0xFF, 0x43, 0xFF, 0x65, 0xFF, 0x87, 0xFF])
        view = memoryview(source).cast("c")[::2]
        self.assertEqual(mod.unpack_u4(view, 0), [])
        self.assertEqual(mod.unpack_u4(view, 1), [1])
        self.assertEqual(mod.unpack_u4(view, 4), [1, 2, 3, 4])
        self.assertEqual(mod.unpack_u4(view, 5), [1, 2, 3, 4, 5])
        self.assertEqual(mod.unpack_u4(view), [1, 2, 3, 4, 5, 6, 7, -8])
        with self.assertRaises(ValueError):
            mod.unpack_u4(view, 9)

    def test_count_limit_uses_view_length(self):
        view = memoryview(bytes([0x21, 0x43, 0x65, 0x87])).cast("H")
        self.assertEqual(mod.unpack_u4(view), [1, 2, 3, 4])
        with self.assertRaises(ValueError):
            mod.unpack_u4(view, 2 * len(view) + 1)
        self.assertEqual(mod.unpack_u4(view.cast("B")), [1, 2, 3, 4, 5, 6, 7, -8])


class ValidationTests(unittest.TestCase):
    def test_invalid_elements_and_ranges(self):
        for value in (True, False, 1.0, "1", None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                mod.pack_u4([1, 2, value])
        for signed, value in ((True, -9), (True, 8), (False, -1), (False, 16)):
            with self.subTest(signed=signed, value=value), self.assertRaises(
                ValueError
            ):
                mod.pack_u4([0, value], signed=signed, order="hi_first")

    def test_invalid_format_even_on_empty_input(self):
        for order in ("", "low", "HI_FIRST", None):
            with self.subTest(order=order):
                with self.assertRaises(ValueError):
                    mod.pack_u4([], order=order)
                with self.assertRaises(ValueError):
                    mod.unpack_u4(b"", 0, order=order)
        with self.assertRaises(TypeError):
            mod.pack_u4([], signed=1)
        with self.assertRaises(TypeError):
            mod.unpack_u4(b"", signed=None)

    def test_invalid_sizes_counts_and_buffers(self):
        with self.assertRaises(ValueError):
            mod.packed_size(-1)
        with self.assertRaises(TypeError):
            mod.packed_size(True)
        with self.assertRaises(TypeError):
            mod.packed_size(1.5)
        for count in (-1, 3, True, 1.0):
            with self.subTest(count=count), self.assertRaises(ValueError):
                mod.unpack_u4(bytes([0x01]), count)
        with self.assertRaises(ValueError):
            mod.roundtrip_nibbles(b"", 1)
        with self.assertRaises(TypeError):
            mod.unpack_u4([0x10])


class DequantizationTests(unittest.TestCase):
    def test_symmetric_short_final_group(self):
        values = [-8, -1, 0, 7, 3]
        result = mod.dequantize_groups(values, [0.5, 2, 0.25], 2)
        self.assertEqual(result, [-4.0, -0.5, 0.0, 14.0, 0.75])
        self.assertIsInstance(result[3], float)
        self.assertEqual(mod.dequantize_groups([3, -2], [0.5], 9), [1.5, -1.0])
        self.assertEqual(mod.dequantize_groups([7, -8], [0, 1.5], 1), [0.0, -12.0])

    def test_asymmetric_groups_cross_byte_boundaries(self):
        # Three codes per group. The fourth code shares a byte with the third.
        data = bytes([0x31, 0x8F, 0xF2])
        values = mod.unpack_u4(data, 5, signed=False)
        self.assertEqual(values, [1, 3, 15, 8, 2])
        result = mod.dequantize_groups(values, [0.5, 2], 3, zero_points=[3, 2.5])
        self.assertEqual(result, [-1.0, 0.0, 6.0, 11.0, -1.0])
        self.assertEqual(
            mod.dequantize_groups([-8, 7], [0.25], 2, zero_points=[-2]),
            [-1.5, 2.25],
        )

    def test_zero_groups(self):
        self.assertEqual(mod.dequantize_groups([], [], 4), [])
        self.assertEqual(mod.dequantize_groups([], [], 4, zero_points=[]), [])
        self.assertEqual(mod.dequantize_groups([], [], 0), [])
        self.assertEqual(mod.dequantize_groups([1], [], 0), [])
        self.assertEqual(mod.dequantize_groups([1], [], -1, zero_points=[]), [])
        with self.assertRaises(ValueError):
            mod.dequantize_groups([], [1.0], 4)
        with self.assertRaises(ValueError):
            mod.dequantize_groups([], [], 4, zero_points=[0])
        with self.assertRaises(ValueError):
            mod.dequantize_groups([1], [1.0], 0)

    def test_group_lengths_and_types(self):
        for wrong_length in ([1], [1, 2, 3]):
            with self.subTest(length=len(wrong_length)):
                with self.assertRaises(ValueError):
                    mod.dequantize_groups([1, 2, 3], wrong_length, 2)
                with self.assertRaises(ValueError):
                    mod.dequantize_groups(
                        [1, 2, 3], [1, 2], 2, zero_points=wrong_length
                    )
        with self.assertRaises(TypeError):
            mod.dequantize_groups([0], [1], True)
        with self.assertRaises(TypeError):
            mod.dequantize_groups([0], [1], 1.0)
        with self.assertRaises(TypeError):
            mod.dequantize_groups([False], [1], 1)
        with self.assertRaises(TypeError):
            mod.dequantize_groups([1.5], [1], 1)


class BoundaryAndStressTests(unittest.TestCase):
    def test_500_random_round_trips_in_all_formats(self):
        rng = random.Random(2027)
        # Include both endpoints and exactly 250 odd lengths without repeats.
        lengths = [0, 1025]
        lengths.extend(rng.sample(range(1, 1025, 2), 249))
        lengths.extend(rng.sample(range(2, 1025, 2), 249))
        for n in lengths:
            for signed in (True, False):
                values = rng.choices(range(-8, 8) if signed else range(16), k=n)
                for order in ("lo_first", "hi_first"):
                    with self.subTest(n=n, signed=signed, order=order):
                        data = mod.pack_u4(values, signed=signed, order=order)
                        self.assertEqual(len(data), (n + 1) // 2)
                        if n % 2:
                            unused = 0xF0 if order == "lo_first" else 0x0F
                            self.assertEqual(data[-1] & unused, 0)
                        decoded = mod.unpack_u4(data, n, signed=signed, order=order)
                        self.assertEqual(decoded, values)

    def test_mixed_type_weights_rejected_at_each_position(self):
        for signed in (True, False):
            for invalid in (3.0, 1.5, True, False, "7"):
                for pos in range(3):
                    values = [0, 3, 7]
                    values[pos] = invalid
                    with self.subTest(signed=signed, invalid=invalid, pos=pos):
                        with self.assertRaises(TypeError):
                            mod.pack_u4(values, signed=signed)

    def test_out_of_range_weights_cannot_wrap_into_nibbles(self):
        for signed, low, high in ((True, -8, 7), (False, 0, 15)):
            for invalid in (low - 1, high + 1):
                for order in ("lo_first", "hi_first"):
                    with self.subTest(signed=signed, invalid=invalid, order=order):
                        with self.assertRaises(ValueError):
                            mod.pack_u4([low, invalid, high], signed=signed, order=order)
                        with self.assertRaises(ValueError):
                            mod.pack_u4([low, high, invalid], signed=signed, order=order)

    def test_fractional_zero_points_and_short_group_lengths(self):
        values = [0, 7, 15, 2, 4]
        scales = [0.5, 2.0]
        offsets = [7.5, 2.25]
        # (0 - 7.5) * 0.5 = -3.75, then the short group starts at (2 - 2.25) * 2.
        result = mod.dequantize_groups(values, scales, 3, zero_points=offsets)
        self.assertEqual(result, [-3.75, -0.25, 3.75, -0.5, 3.5])
        for wrong in ([7.5], [7.5, 2.25, 0.5]):
            with self.subTest(length=len(wrong)):
                with self.assertRaises(ValueError):
                    mod.dequantize_groups(values, scales, 3, zero_points=wrong)
                with self.assertRaises(ValueError):
                    mod.dequantize_groups(values, wrong, 3, zero_points=offsets)

    def test_100000_weights_pack_and_unpack_under_two_seconds(self):
        values = [i % 16 - 8 for i in range(100_000)]
        start = time.perf_counter()
        data = mod.pack_u4(values)
        decoded = mod.unpack_u4(data, len(values))
        elapsed = time.perf_counter() - start
        self.assertEqual(len(data), 50_000)
        self.assertEqual(decoded, values)
        self.assertLess(elapsed, 2.0)


if __name__ == "__main__":
    unittest.main()
