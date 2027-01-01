"""CPU-only FP8 reference vectors, exhaustive round trips and rounding tests."""

import importlib.util
import io
import math
import random
import struct
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError, replace
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    "_runtime_reliability_fp8_codec",
    Path(__file__).resolve().parents[2] / "python/cuda_a770/_fp8_codec.py",
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

E4 = mod.E4M3FN
E5 = mod.E5M2


def _adjacent_f32(positive, step):
    """Step by one binary32 representation around a positive exact float."""
    word = struct.unpack("<I", struct.pack("<f", positive))[0]
    return struct.unpack("<f", struct.pack("<I", word + step))[0]


class TestFP8Format(unittest.TestCase):
    def test_layout_and_limits(self):
        self.assertEqual(E4.name, "e4m3fn")
        self.assertEqual((E4.exp_bits, E4.mant_bits, E4.bias), (4, 3, 7))
        self.assertFalse(E4.has_inf)
        self.assertTrue(E4.has_nan)
        self.assertEqual(E4.nan_code, 0x7F)
        self.assertEqual(E4.max_normal, (1 + 6 / 8) * 2**8)
        self.assertEqual(E4.min_normal, 1 / 64)
        self.assertEqual(E4.min_subnormal, 1 / 512)
        self.assertEqual(E5.name, "e5m2")
        self.assertEqual((E5.exp_bits, E5.mant_bits, E5.bias), (5, 2, 15))
        self.assertTrue(E5.has_inf)
        self.assertTrue(E5.has_nan)
        self.assertEqual(E5.nan_code, 0x7F)
        self.assertEqual(E5.max_normal, (1 + 3 / 4) * 2**15)
        self.assertEqual(E5.min_normal, 1 / 16384)
        self.assertEqual(E5.min_subnormal, 1 / 65536)
        with self.assertRaises(FrozenInstanceError):
            E4.bias = 8

    def test_e4m3fn_known_finite_values(self):
        vectors = [
            (0x01, 1 / 512), (0x03, 3 / 512), (0x07, 7 / 512),
            (0x08, 1 / 64), (0x09, 9 / 512), (0x0F, 15 / 512),
            (0x10, 1 / 32), (0x20, 0.125), (0x30, 0.5),
            (0x37, 0.9375), (0x38, 1.0), (0x39, 1.125),
            (0x3C, 1.5), (0x3F, 1.875), (0x40, 2.0),
            (0x41, 2.25), (0x50, 8.0), (0x70, 128.0),
            (0x77, 240.0), (0x78, 256.0), (0x79, 288.0),
            (0x7D, 416.0), (0x7E, 448.0), (0x81, -1 / 512),
            (0x88, -1 / 64), (0xB8, -1.0), (0xC4, -3.0), (0xFE, -448.0),
        ]
        for code, value in vectors:
            with self.subTest(code=code):
                self.assertEqual(mod.decode_e4m3(code), value)
                self.assertEqual(mod.encode(value, E4), code)

    def test_e5m2_known_finite_values(self):
        vectors = [
            (0x01, 1 / 65536), (0x02, 1 / 32768), (0x03, 3 / 65536),
            (0x04, 1 / 16384), (0x05, 5 / 65536), (0x07, 7 / 65536),
            (0x08, 1 / 8192), (0x10, 1 / 2048), (0x30, 0.125),
            (0x38, 0.5), (0x3B, 0.875), (0x3C, 1.0),
            (0x3D, 1.25), (0x3E, 1.5), (0x3F, 1.75),
            (0x40, 2.0), (0x41, 2.5), (0x50, 32.0),
            (0x70, 8192.0), (0x77, 28672.0), (0x78, 32768.0),
            (0x79, 40960.0), (0x7A, 49152.0), (0x7B, 57344.0),
            (0x81, -1 / 65536), (0x84, -1 / 16384), (0xBC, -1.0),
            (0xC2, -3.0), (0xFB, -57344.0),
        ]
        for code, value in vectors:
            with self.subTest(code=code):
                self.assertEqual(mod.decode_e5m2(code), value)
                self.assertEqual(mod.encode(value, E5), code)

    def test_signed_zero_and_underflow(self):
        for fmt in (E4, E5):
            for sign, mask in ((1.0, 0), (-1.0, 0x80)):
                with self.subTest(fmt=fmt.name, sign=sign):
                    zero = mod.decode(mask, fmt)
                    self.assertEqual(zero, 0.0)
                    self.assertEqual(math.copysign(1, zero), sign)
                    self.assertEqual(mod.encode(sign * 0.0, fmt), mask)
                    self.assertEqual(mod.encode(sign * 2.0**-150, fmt), mask)
                    self.assertEqual(mod.encode(sign * 2.0**-149, fmt), mask)
                    self.assertEqual(mod.encode(sign * 2.0**-126, fmt), mask)
                    half = sign * fmt.min_subnormal / 2
                    self.assertEqual(mod.encode(half, fmt), mask)
                    self.assertEqual(mod.encode(half * 3, fmt), mask | 2)

    def test_special_value_decoders(self):
        self.assertTrue(math.isnan(mod.decode_e4m3(0x7F)))
        self.assertTrue(math.isnan(mod.decode_e4m3(0xFF)))
        self.assertEqual(mod.decode_e5m2(0x7C), math.inf)
        self.assertEqual(mod.decode_e5m2(0xFC), -math.inf)
        for code in (0x7D, 0x7E, 0x7F, 0xFD, 0xFE, 0xFF):
            self.assertTrue(math.isnan(mod.decode_e5m2(code)))

    def test_all_codes_round_trip_and_nan_classification(self):
        for fmt, nans, infinities in (
            (E4, {0x7F, 0xFF}, {}),
            (E5, {0x7D, 0x7E, 0x7F, 0xFD, 0xFE, 0xFF},
             {0x7C: math.inf, 0xFC: -math.inf}),
        ):
            for code in range(256):
                with self.subTest(fmt=fmt.name, code=code):
                    value = mod.decode(code, fmt)
                    self.assertIsInstance(value, float)
                    self.assertIs(mod.is_nan_code(code, fmt), code in nans)
                    if code in nans:
                        self.assertTrue(math.isnan(value))
                        self.assertEqual(mod.encode(value, fmt), 0x7F)
                        self.assertEqual(mod.encode(value, fmt, saturate=False), 0x7F)
                    else:
                        if code in infinities:
                            self.assertEqual(value, infinities[code])
                        else:
                            self.assertTrue(math.isfinite(value))
                        self.assertEqual(mod.encode(value, fmt), code)
                        self.assertEqual(mod.encode(value, fmt, saturate=False), code)

    def test_invalid_codes(self):
        for decoder in (mod.decode_e4m3, mod.decode_e5m2):
            for bad in (True, False, 1.0, "1", None, b"1"):
                with self.assertRaises(TypeError):
                    decoder(bad)
            for bad in (-1, 256, 1 << 65):
                with self.assertRaises(ValueError):
                    decoder(bad)
        for func in (mod.is_nan_code, mod.decode):
            with self.assertRaises(TypeError):
                func(True, E4)
            with self.assertRaises(TypeError):
                func(0.0, E5)
            with self.assertRaises(ValueError):
                func(256, E4)
            with self.assertRaises(ValueError):
                func(-1, E5)

    def test_invalid_formats(self):
        unsupported = replace(E4, bias=8)
        for func in (mod.decode, mod.is_nan_code, mod.encode):
            with self.assertRaises(TypeError):
                func(0, "e4m3fn")
            with self.assertRaises(ValueError):
                func(0, unsupported)


class TestFP8Encode(unittest.TestCase):
    def test_exact_ties_and_carry(self):
        self.assertEqual(mod.encode(1.0625, E4), 0x38)
        self.assertEqual(mod.encode(1.1875, E4), 0x3A)
        self.assertEqual(mod.encode(1.9375, E4), 0x40)
        self.assertEqual(mod.encode(248, E4), 0x78)
        self.assertEqual(mod.encode(432, E4), 0x7E)
        self.assertEqual(mod.encode(7.5 / 512, E4), 0x08)
        self.assertEqual(mod.encode(1.125, E5), 0x3C)
        self.assertEqual(mod.encode(1.375, E5), 0x3E)
        self.assertEqual(mod.encode(1.875, E5), 0x40)
        self.assertEqual(mod.encode(53248, E5), 0x7A)
        self.assertEqual(mod.encode(3.5 / 65536, E5), 0x04)

    def test_every_finite_midpoint_and_neighboring_f32_values(self):
        for fmt, last in ((E4, 0x7E), (E5, 0x7B)):
            for low in range(last):
                high = low + 1
                mid = (mod.decode(low, fmt) + mod.decode(high, fmt)) / 2
                even = high if low % 2 else low
                below = _adjacent_f32(mid, -1)
                above = _adjacent_f32(mid, 1)
                with self.subTest(fmt=fmt.name, low=low):
                    self.assertEqual(mod.encode(below, fmt), low)
                    self.assertEqual(mod.encode(mid, fmt), even)
                    self.assertEqual(mod.encode(above, fmt), high)
                    self.assertEqual(mod.encode(-below, fmt), 0x80 | low)
                    self.assertEqual(mod.encode(-mid, fmt), 0x80 | even)
                    self.assertEqual(mod.encode(-above, fmt), 0x80 | high)

    def test_binary32_conversion_precedes_fp8_rounding(self):
        # These binary64 neighbors round back to the exact tie in binary32.
        self.assertEqual(mod.encode(math.nextafter(1.0625, math.inf), E4), 0x38)
        self.assertEqual(mod.encode(math.nextafter(1.1875, 0.0), E4), 0x3A)
        self.assertEqual(mod.encode(math.nextafter(1.125, math.inf), E5), 0x3C)
        self.assertEqual(mod.encode(math.nextafter(1.375, 0.0), E5), 0x3E)

    def test_finite_overflow_matrix(self):
        self.assertEqual(mod.encode(1000.0, E4, saturate=True), 0x7E)
        self.assertEqual(mod.encode(-1000.0, E4, saturate=False), 0xFF)
        self.assertEqual(mod.encode(65536, E5, saturate=True), 0x7B)
        self.assertEqual(mod.encode(-65536, E5, saturate=False), 0xFC)
        for fmt, last, overflow in ((E4, 0x7E, 0x7F), (E5, 0x7B, 0x7C)):
            limit = fmt.max_normal
            near = (_adjacent_f32(limit, -1), limit, math.nextafter(limit, math.inf))
            for sign, mask in ((1, 0), (-1, 0x80)):
                for x in near:
                    self.assertEqual(mod.encode(sign * x, fmt), mask | last)
                    self.assertEqual(
                        mod.encode(sign * x, fmt, saturate=False), mask | last
                    )
                for x in (_adjacent_f32(limit, 1), limit + 1, 1e6, 1e100, 1 << 4096):
                    with self.subTest(fmt=fmt.name, sign=sign, x=x):
                        self.assertEqual(mod.encode(sign * x, fmt), mask | last)
                        self.assertEqual(
                            mod.encode(sign * x, fmt, saturate=False), mask | overflow
                        )

    def test_infinity_and_nan_inputs(self):
        self.assertEqual(mod.encode(math.inf, E4), 0x7E)
        self.assertEqual(mod.encode(-math.inf, E4), 0xFE)
        self.assertEqual(mod.encode(math.inf, E4, saturate=False), 0x7F)
        self.assertEqual(mod.encode(-math.inf, E4, saturate=False), 0xFF)
        for saturate in (True, False):
            self.assertEqual(mod.encode(math.inf, E5, saturate=saturate), 0x7C)
            self.assertEqual(mod.encode(-math.inf, E5, saturate=saturate), 0xFC)
            for fmt in (E4, E5):
                self.assertEqual(mod.encode(math.nan, fmt, saturate=saturate), 0x7F)
                self.assertEqual(mod.encode(-math.nan, fmt, saturate=saturate), 0x7F)

    def test_encode_input_types(self):
        self.assertEqual(mod.encode(True, E4), 0x38)
        self.assertEqual(mod.encode(False, E5), 0x00)
        self.assertEqual(mod.encode(-1, E5), 0xBC)
        for bad in (None, "1", b"2", 1j, [0], object()):
            with self.assertRaises(TypeError):
                mod.encode(bad, E4)
        with self.assertRaises(TypeError):
            mod.encode(1, E4, saturate=1)
        with self.assertRaises(TypeError):
            mod.encode(1, E4, False)


class TestFP8BatchAndCLI(unittest.TestCase):
    def test_pack_bytes(self):
        values = [0.0, -0.0, 1, -2, 65536, -math.inf, math.nan]
        packed4 = mod.encode_e4m3_bytes(iter(values))
        packed5 = mod.encode_e5m2_bytes(iter(values))
        self.assertIsInstance(packed4, bytes)
        self.assertIsInstance(packed5, bytes)
        self.assertEqual(packed4, bytes([0, 0x80, 0x38, 0xC0, 0x7E, 0xFE, 0x7F]))
        self.assertEqual(packed5, bytes([0, 0x80, 0x3C, 0xC0, 0x7B, 0xFC, 0x7F]))
        self.assertEqual(mod.encode_e4m3_bytes([-500], saturate=False), bytes([0xFF]))
        self.assertEqual(mod.encode_e5m2_bytes([65536], saturate=False), bytes([0x7C]))

    def test_unpack_bytes(self):
        e4 = mod.decode_e4m3_bytes(bytes([0x80, 0x01, 0x38, 0xFE, 0xFF]))
        self.assertEqual(e4[:4], [-0.0, 1 / 512, 1.0, -448.0])
        self.assertEqual(math.copysign(1, e4[0]), -1)
        self.assertTrue(math.isnan(e4[4]))
        e5 = mod.decode_e5m2_bytes(bytearray([0x04, 0xBC, 0x7C, 0xFC, 0x7D]))
        self.assertEqual(e5[:4], [1 / 16384, -1.0, math.inf, -math.inf])
        self.assertTrue(math.isnan(e5[4]))

    def test_empty_and_invalid_sequences(self):
        for pack in (mod.encode_e4m3_bytes, mod.encode_e5m2_bytes):
            self.assertEqual(pack([]), b"")
            with self.assertRaises(TypeError):
                pack([0, "2"])
        for unpack in (mod.decode_e4m3_bytes, mod.decode_e5m2_bytes):
            self.assertEqual(unpack(b""), [])
            with self.assertRaises(TypeError):
                unpack("abc")
        self.assertEqual(mod.to_torch_float8_bits([]), [])

    def test_dtype_names_and_codes(self):
        values = [1.0, -0.0, 65536]
        self.assertEqual(mod.to_torch_float8_bits(values), [0x38, 0x80, 0x7E])
        self.assertEqual(mod.to_torch_float8_bits(values, "e5m2"), [0x3C, 0x80, 0x7B])
        self.assertEqual(mod.to_torch_float8_bits([-1], "torch.float8_e4m3fn"), [0xB8])
        self.assertEqual(mod.to_torch_float8_bits([-1], "float8_e5m2"), [0xBC])
        with self.assertRaises(ValueError):
            mod.to_torch_float8_bits([], "e4m3fnuz")
        with self.assertRaises(TypeError):
            mod.to_torch_float8_bits([1], None)

    def test_cli(self):
        for args, expected in (
            (["encode", "1", "-0.0", "448"], "0x38 0x80 0x7E\n"),
            (["decode", "0x38", "128", "0x7E"], "1.0 -0.0 448.0\n"),
            (["decode", "08", "0x10"], "0.015625 0.03125\n"),
            (["--format", "e5m2", "encode", "--no-saturate", "65536"], "0x7C\n"),
            (["--format", "e5m2", "decode", "124", "0xFC", "125"], "inf -inf nan\n"),
        ):
            with self.subTest(args=args), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(mod.main(args), 0)
                self.assertEqual(out.getvalue(), expected)
        err = io.StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit) as raised:
            mod.main(["decode", "256"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("[0, 255]", err.getvalue())


class TestFP8Stress(unittest.TestCase):
    def test_negative_zero_across_scalar_and_batch_paths(self):
        for fmt, decode_one, pack, unpack in (
            (E4, mod.decode_e4m3, mod.encode_e4m3_bytes, mod.decode_e4m3_bytes),
            (E5, mod.decode_e5m2, mod.encode_e5m2_bytes, mod.decode_e5m2_bytes),
        ):
            for saturate in (False, True):
                code = mod.encode(-0.0, fmt, saturate=saturate)
                self.assertEqual(code, 0x80)
                self.assertEqual(math.copysign(1.0, mod.decode(code, fmt)), -1.0)
                self.assertEqual(math.copysign(1.0, decode_one(code)), -1.0)
                data = pack([-0.0, 0.0, -fmt.min_subnormal / 2], saturate=saturate)
                self.assertEqual(data, bytes([0x80, 0, 0x80]))
                zeros = unpack(data)
                self.assertEqual(zeros, [0.0, 0.0, 0.0])
                self.assertEqual(
                    [math.copysign(1.0, x) for x in zeros], [-1.0, 1.0, -1.0]
                )

    def test_random_relative_error_and_rne_idempotence(self):
        rng = random.Random(8273)
        for fmt, last in ((E4, 0x7E), (E5, 0x7B)):
            # Build the grid independently by accumulating exact binary steps.
            width = 1 << fmt.mant_bits
            grid = [0.0]
            for code in range(last):
                step = fmt.min_subnormal * 2 ** max(0, code // width - 1)
                grid.append(grid[-1] + step)
            self.assertEqual(grid[-1], fmt.max_normal)
            edges = (0, width - 1, width, last - 1)
            for i in range(20_000):
                # Stratify by normal, subnormal, limit and exponent transition.
                if i % 4 == 0:
                    low = rng.randrange(width, last)
                elif i % 4 == 1:
                    low = rng.randrange(width)
                elif i % 4 == 2:
                    low = rng.choice(edges)
                else:
                    low = rng.randrange(width, last, width) - 1
                gap = grid[low + 1] - grid[low]
                magnitude = grid[low + 1] - rng.random() * gap
                sign = rng.choice((0, 0x80))
                x = -magnitude if sign else magnitude
                code = mod.encode(x, fmt)
                y = mod.decode(code, fmt)
                case = (fmt.name, i, x, code, y)
                self.assertLessEqual(abs(y - x) / magnitude, (gap / 2) / magnitude, case)
                self.assertEqual(mod.encode(y, fmt), code, case)

                f32 = struct.unpack("<f", struct.pack("<f", magnitude))[0]
                middle = grid[low] + gap / 2
                up = f32 > middle or (f32 == middle and low % 2 == 1)
                self.assertEqual(code, sign | (low + int(up)), case)

    def test_batch_matches_scalar_with_memoryviews(self):
        raw = bytes(range(256))
        matrix = memoryview(raw).cast("H", shape=(8, 16))
        for fmt, pack, unpack in (
            (E4, mod.encode_e4m3_bytes, mod.decode_e4m3_bytes),
            (E5, mod.encode_e5m2_bytes, mod.decode_e5m2_bytes),
        ):
            values = [mod.decode(c, fmt) for c in raw]
            values.extend([1.0625, -1.375, 1e10, -1e10, math.inf, -math.inf])
            # Numeric views supply values to encode, byte views supply FP8 codes.
            doubles = memoryview(struct.pack(f"={len(values)}d", *values)).cast("d")
            for saturate in (True, False):
                expected = bytes(mod.encode(x, fmt, saturate=saturate) for x in values)
                self.assertEqual(pack(doubles, saturate=saturate), expected)
                self.assertEqual(pack(iter(values), saturate=saturate), expected)
            for data in (
                raw, bytearray(raw), memoryview(raw), memoryview(raw)[::-2],
                memoryview(bytearray(raw)).cast("b"), memoryview(raw).cast("H"),
                memoryview(raw)[:0], matrix, matrix[1::2], matrix[:0],
            ):
                with self.subTest(fmt=fmt.name, data=type(data), size=len(data)):
                    decoded = unpack(data)
                    codes = bytes(data)
                    self.assertEqual(len(decoded), len(codes))
                    for got, c in zip(decoded, codes, strict=True):
                        expected = mod.decode(c, fmt)
                        if math.isnan(expected):
                            self.assertTrue(math.isnan(got))
                        else:
                            self.assertEqual(got, expected)
                            self.assertEqual(
                                math.copysign(1.0, got), math.copysign(1.0, expected)
                            )

    def test_input_type_and_range_matrix(self):
        for fmt, decode_one, pack, unpack in (
            (E4, mod.decode_e4m3, mod.encode_e4m3_bytes, mod.decode_e4m3_bytes),
            (E5, mod.decode_e5m2, mod.encode_e5m2_bytes, mod.decode_e5m2_bytes),
        ):
            for bad, error in (
                (-1, ValueError), (256, ValueError), (True, TypeError),
                (False, TypeError), ("1.0", TypeError), (None, TypeError),
                (-1.0, TypeError), (math.inf, TypeError), (math.nan, TypeError),
            ):
                with self.subTest(fmt=fmt.name, bad=bad):
                    with self.assertRaises(error):
                        decode_one(bad)
                    with self.assertRaises(error):
                        mod.decode(bad, fmt)
                    with self.assertRaises(error):
                        mod.is_nan_code(bad, fmt)
                    with self.assertRaises(TypeError):
                        unpack(bad)
            for bad in ("1.0", None, 1j, [1]):
                with self.assertRaises(TypeError):
                    mod.encode(bad, fmt)
                with self.assertRaises(TypeError):
                    pack([1, bad])
            for inputs in ([1.0], []):
                with self.subTest(fmt=fmt.name, inputs=inputs):
                    with self.assertRaises(TypeError):
                        pack(inputs, saturate=1)

    def test_e5m2_all_signs_and_payloads(self):
        nan_fields = []
        infinities = []
        for c in range(256):
            sign, exponent, fraction = c >> 7, (c >> 2) & 31, c & 3
            # E5M2 shares the sign, biased exponent and top two fraction bits
            # with binary16, so appending eight zero bits gives an exact oracle.
            half = struct.unpack("<e", struct.pack("<H", c << 8))[0]
            value = mod.decode_e5m2(c)
            is_nan = exponent == 31 and fraction != 0
            self.assertIs(mod.is_nan_code(c, E5), is_nan)
            self.assertIs(math.isnan(half), is_nan)
            if is_nan:
                nan_fields.append((sign, fraction))
                self.assertTrue(math.isnan(value))
                self.assertEqual(struct.pack("<d", value), struct.pack("<d", math.nan))
                self.assertEqual(mod.encode(value, E5), 0x7F)
                self.assertEqual(mod.encode(half, E5, saturate=False), 0x7F)
            else:
                self.assertEqual(value, half)
                self.assertEqual(math.copysign(1.0, value), -1.0 if sign else 1.0)
                self.assertEqual(mod.encode(value, E5), c)
                self.assertEqual(mod.encode(value, E5, saturate=False), c)
                if math.isinf(value):
                    infinities.append((c, value))
        self.assertEqual(infinities, [(0x7C, math.inf), (0xFC, -math.inf)])
        self.assertEqual(nan_fields, [(0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3)])


if __name__ == "__main__":
    unittest.main()
