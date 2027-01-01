"""CPU-only bit vectors and independent checks for the BF16 codec."""

import importlib.util
import math
import random
import struct
import sys
import unittest
from bisect import bisect_left
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    "_cuda_a770_bf16_round_under_test",
    Path(__file__).resolve().parents[2] / "python/cuda_a770/_bf16_round.py",
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class TestBF16Round(unittest.TestCase):
    def test_fp32_words(self):
        self.assertEqual(mod.f32_to_bits(1.0), 0x3F800000)
        self.assertEqual(mod.f32_to_bits(-2), 0xC0000000)
        self.assertEqual(mod.f32_to_bits(True), 0x3F800000)
        self.assertEqual(mod.f32_to_bits(False), 0x00000000)
        self.assertEqual(mod.f32_to_bits(-0.0), 0x80000000)
        self.assertEqual(mod.f32_to_bits(2.0**-149), 0x00000001)
        self.assertEqual(mod.f32_to_bits(-2.0**-151), 0x80000000)
        self.assertEqual(mod.bits_to_f32(0x00000001), 2.0**-149)
        self.assertEqual(mod.bits_to_f32(0x7F7FFFFF), (2**24 - 1) * 2.0**104)
        self.assertEqual(mod.bits_to_f32(0xFF800000), -math.inf)
        self.assertTrue(math.isnan(mod.bits_to_f32(0xFFFFFFFF)))

    def test_overflow_to_signed_infinity(self):
        self.assertEqual(mod.f32_to_bits(1e300), 0x7F800000)
        self.assertEqual(mod.f32_to_bits(-1e300), 0xFF800000)
        self.assertEqual(mod.f32_to_bits(1 << 2048), 0x7F800000)
        self.assertEqual(mod.f32_to_bits(-(1 << 2048)), 0xFF800000)
        self.assertEqual(mod.to_bf16(1e300), 0x7F80)
        self.assertEqual(mod.to_bf16(-1e300, rounding="truncate"), 0xFF80)

    def test_known_encodings(self):
        for value, code in (
            (1.0, 0x3F80),
            (2.0, 0x4000),
            (0.5, 0x3F00),
            (-1.0, 0xBF80),
            (0.0, 0x0000),
            (-0.0, 0x8000),
            (math.inf, 0x7F80),
            (-math.inf, 0xFF80),
        ):
            with self.subTest(code=hex(code)):
                self.assertEqual(mod.to_bf16(value), code)
                self.assertEqual(mod.to_bf16(value, rounding="truncate"), code)
                self.assertEqual(mod.from_bf16(code), value)
                self.assertEqual(mod.f32_to_bits(value), code << 16)
        self.assertEqual(math.copysign(1.0, mod.from_bf16(0x8000)), -1.0)
        self.assertEqual(math.copysign(1.0, mod.from_bf16(0x0000)), 1.0)

    def test_bf16_extrema(self):
        self.assertEqual(mod.from_bf16(0x7F7F), mod.bits_to_f32(0x7F7F0000))
        self.assertEqual(mod.from_bf16(0x7F7F), 3.3895313892515355e38)
        self.assertEqual(mod.from_bf16(0xFF7F), -255 * 2.0**120)
        self.assertEqual(mod.from_bf16(0x0080), 2.0**-126)
        self.assertEqual(mod.from_bf16(0x007F), 127 * 2.0**-133)
        self.assertEqual(mod.from_bf16(0x0001), 2.0**-133)
        self.assertEqual(mod.from_bf16(0x8001), -2.0**-133)
        self.assertEqual(mod.bits_to_f32(0x00010000), 2.0**-133)

    def test_midpoints_and_signs(self):
        for hi, lo, expected in (
            (0x3F80, 0x7FFF, 0x3F80),
            (0x3F80, 0x8001, 0x3F81),
            (0x3F80, 0x8000, 0x3F80),
            (0x3F81, 0x8000, 0x3F82),
            (0x3F81, 0x7FFF, 0x3F81),
            (0x3FFF, 0x8000, 0x4000),
        ):
            for sign in (0, 0x8000):
                word = ((hi << 16) | lo) | (sign << 16)
                with self.subTest(word=hex(word)):
                    self.assertEqual(mod.fp32_bits_to_bf16(word), sign | expected)
                    self.assertEqual(
                        mod.fp32_bits_to_bf16(word, rounding="truncate"), sign | hi
                    )

    def test_numeric_input_first_rounds_to_fp32(self):
        value = 1.0 + 2.0**-8 + 2.0**-30
        self.assertEqual(mod.f32_to_bits(value), 0x3F808000)
        self.assertEqual(mod.to_bf16(value), 0x3F80)
        just_above = mod.bits_to_f32(0x3F808001)
        self.assertEqual(mod.to_bf16(just_above), 0x3F81)
        self.assertEqual(mod.to_bf16(-just_above, rounding="truncate"), 0xBF80)

    def test_underflow_and_subnormal_carry(self):
        self.assertEqual(mod.fp32_bits_to_bf16(0x00000001), 0x0000)
        self.assertEqual(mod.fp32_bits_to_bf16(0x00008000), 0x0000)
        self.assertEqual(mod.fp32_bits_to_bf16(0x80008000), 0x8000)
        self.assertEqual(mod.fp32_bits_to_bf16(0x00008001), 0x0001)
        self.assertEqual(mod.fp32_bits_to_bf16(0x80008001), 0x8001)
        self.assertEqual(mod.fp32_bits_to_bf16(0x00018000), 0x0002)
        self.assertEqual(mod.fp32_bits_to_bf16(0x007F7FFF), 0x007F)
        self.assertEqual(mod.fp32_bits_to_bf16(0x007F8000), 0x0080)
        self.assertEqual(mod.fp32_bits_to_bf16(0x807F8000), 0x8080)
        self.assertEqual(mod.fp32_bits_to_bf16(0x007FFFFF, rounding="truncate"), 0x007F)

    def test_max_finite_carry_to_infinity(self):
        self.assertEqual(mod.fp32_bits_to_bf16(0x7F7F0000), 0x7F7F)
        self.assertEqual(mod.fp32_bits_to_bf16(0x7F7F7FFF), 0x7F7F)
        self.assertEqual(mod.fp32_bits_to_bf16(0x7F7F8000), 0x7F80)
        self.assertEqual(mod.fp32_bits_to_bf16(0xFF7F8000), 0xFF80)
        self.assertEqual(mod.fp32_bits_to_bf16(0x7F7FFFFF), 0x7F80)
        self.assertEqual(mod.fp32_bits_to_bf16(0x7F7F8000, rounding="truncate"), 0x7F7F)
        self.assertEqual(mod.fp32_bits_to_bf16(0xFF7FFFFF, rounding="truncate"), 0xFF7F)

    def test_nan_payloads_bypass_rounding(self):
        for word, quiet, preserved in (
            (0x7F800001, 0x7FC0, 0x7F81),
            (0x7F80FFFF, 0x7FC0, 0x7F81),
            (0x7F82FFFF, 0x7FC2, 0x7F82),
            (0x7FBF8000, 0x7FFF, 0x7FBF),
            (0x7FC00000, 0x7FC0, 0x7FC0),
            (0x7FC28001, 0x7FC2, 0x7FC2),
            (0x7FFF8000, 0x7FFF, 0x7FFF),
            (0x7FFFFFFF, 0x7FFF, 0x7FFF),
        ):
            for sign in (0, 0x8000):
                raw = word | (sign << 16)
                for mode in ("rne", "truncate"):
                    with self.subTest(raw=hex(raw), mode=mode):
                        self.assertEqual(
                            mod.fp32_bits_to_bf16(raw, rounding=mode), quiet | sign
                        )
                        self.assertEqual(
                            mod.fp32_bits_to_bf16(raw, rounding=mode, quiet_nan=False),
                            preserved | sign,
                        )
        self.assertEqual(mod.fp32_bits_to_bf16(0x7F800000, quiet_nan=False), 0x7F80)
        negative_nan = mod.bits_to_f32(0xFFC20000)
        self.assertEqual(mod.to_bf16(negative_nan, quiet_nan=False), 0xFFC2)

    def test_all_bf16_codes(self):
        for code in range(1 << 16):
            value = mod.from_bf16(code)
            encoded = mod.to_bf16(value)
            if (code & 0x7FFF) > 0x7F80:
                self.assertTrue(math.isnan(value))
                self.assertGreater(encoded & 0x7FFF, 0x7F80)
                self.assertEqual(encoded & 0x0040, 0x0040)
            else:
                self.assertEqual(encoded, code)

    def test_finite_sign_symmetry(self):
        rng = random.Random(11)
        for _ in range(10_000):
            value = mod.bits_to_f32(rng.randrange(0x7F800000))
            self.assertEqual(mod.to_bf16(-value), mod.to_bf16(value) ^ 0x8000)

    def test_rne_against_neighbor_distances(self):
        # Binary search on decoded magnitudes avoids splitting the FP32 word.
        # The hypothetical next finite value defines the overflow midpoint.
        grid = [mod.from_bf16(code) for code in range(0x7F80)]
        grid.append(2.0**128)
        rng = random.Random(7)
        for _ in range(100_000):
            word = rng.randrange(2**32)
            x = abs(mod.bits_to_f32(word))
            sign = 0x8000 if word >= 2**31 else 0
            if math.isnan(x):
                nearest = 0x7FC0 | ((word >> 16) & 0x003F)
            elif math.isinf(x):
                nearest = 0x7F80
            elif x == 0:
                nearest = 0
            else:
                upper = bisect_left(grid, x)
                lower = upper - 1
                down = x - grid[lower]
                up = grid[upper] - x
                if up == down:
                    nearest = lower if lower % 2 == 0 else upper
                else:
                    nearest = lower if down < up else upper
            self.assertEqual(mod.fp32_bits_to_bf16(word), sign | nearest, hex(word))

    def test_little_endian_batches(self):
        values = [1.0, -0.0, 0.5, -math.inf, 2.0**-133]
        data = bytes([0x80, 0x3F, 0, 0x80, 0, 0x3F, 0x80, 0xFF, 1, 0])
        self.assertEqual(mod.encode_bf16_bytes(iter(values)), data)
        decoded = mod.decode_bf16_bytes(data)
        self.assertEqual(decoded, values)
        self.assertEqual(math.copysign(1.0, decoded[1]), -1.0)
        self.assertEqual(mod.decode_bf16_bytes(bytearray(data)), values)
        self.assertEqual(mod.encode_bf16_bytes([]), b"")
        self.assertEqual(mod.decode_bf16_bytes(b""), [])
        self.assertTrue(math.isnan(mod.decode_bf16_bytes(struct.pack("<H", 0x7F81))[0]))

    def test_batch_rounding(self):
        x = mod.bits_to_f32(0x3F818000)
        self.assertEqual(
            mod.encode_bf16_bytes([x, -x]), struct.pack("<HH", 0x3F82, 0xBF82)
        )
        self.assertEqual(
            mod.encode_bf16_bytes([x, -x], rounding="truncate"),
            struct.pack("<HH", 0x3F81, 0xBF81),
        )
        nan_values = mod.decode_bf16_bytes(struct.pack("<HH", 0x7F81, 0xFF82))
        for mode in ("rne", "truncate"):
            self.assertEqual(
                mod.encode_bf16_bytes(nan_values, rounding=mode),
                struct.pack("<HH", 0x7FC1, 0xFFC2),
            )

    def test_invalid_words(self):
        for convert, width in (
            (mod.bits_to_f32, 32),
            (mod.fp32_bits_to_bf16, 32),
            (mod.from_bf16, 16),
        ):
            for word in (False, True, "1", 1.0, None):
                self.assertRaises(TypeError, convert, word)
            self.assertRaises(ValueError, convert, -1)
            self.assertRaises(ValueError, convert, 1 << width)

    def test_invalid_modes_and_values(self):
        for value in ("1.0", None, 1j, b"1"):
            self.assertRaises(TypeError, mod.f32_to_bits, value)
            self.assertRaises(TypeError, mod.to_bf16, value)
        self.assertRaises(TypeError, mod.to_bf16, True)
        for convert in (mod.fp32_bits_to_bf16, mod.to_bf16):
            self.assertRaises(TypeError, convert, 0, quiet_nan=1)
            self.assertRaises(TypeError, convert, 0, rounding=False)
            self.assertRaises(ValueError, convert, 0, rounding="stochastic")
        self.assertRaises(ValueError, mod.fp32_bits_to_bf16, 0x7FC00000, rounding="RNE")
        self.assertRaises(ValueError, mod.encode_bf16_bytes, [], rounding="")

    def test_invalid_batches(self):
        self.assertRaises(ValueError, mod.decode_bf16_bytes, bytes([1]))
        self.assertRaises(ValueError, mod.decode_bf16_bytes, bytes([0, 1, 2]))
        for data in (True, "00", [0, 1], None):
            self.assertRaises(TypeError, mod.decode_bf16_bytes, data)
        for values in (False, "", "1", [True], [1.0, "2"]):
            self.assertRaises(TypeError, mod.encode_bf16_bytes, values)


class TestBF16Boundaries(unittest.TestCase):
    def test_truncate_midpoints_and_signaling_payloads(self):
        for word, expected in (
            (0x3F807FFF, 0x3F80),
            (0x3F808001, 0x3F80),
            (0x3F808000, 0x3F80),
            (0x3F818000, 0x3F81),
        ):
            value = mod.bits_to_f32(word)
            self.assertEqual(mod.fp32_bits_to_bf16(word, rounding="truncate"), expected)
            self.assertEqual(mod.to_bf16(value, rounding="truncate"), expected)
            self.assertEqual(
                mod.to_bf16(-value, rounding="truncate"), expected | 0x8000
            )

        # A float conversion could quiet these signaling NaNs before the test.
        for sign in (0, 0x8000):
            for payload in range(0x40):
                word = ((sign | 0x7F80 | payload) << 16) | 0xFFFF
                for mode in ("truncate", "rne"):
                    code = mod.fp32_bits_to_bf16(word, rounding=mode, quiet_nan=False)
                    self.assertEqual(code & 0xFF80, sign | 0x7F80)
                    self.assertEqual(code & 0x40, 0)
                    self.assertNotEqual(code & 0x7F, 0)
                    self.assertEqual(code & 0x7F, payload or 1)

    def test_float64_overflow_through_both_encoders(self):
        for value, expected_word, expected_code in (
            (1e300, 0x7F800000, 0x7F80),
            (-1e300, 0xFF800000, 0xFF80),
        ):
            self.assertTrue(math.isfinite(value))
            word = mod.f32_to_bits(value)
            self.assertEqual(word, expected_word)
            for mode in ("rne", "truncate"):
                self.assertEqual(
                    mod.fp32_bits_to_bf16(word, rounding=mode), expected_code
                )
                code = mod.to_bf16(value, rounding=mode)
                self.assertEqual(code, expected_code)
                self.assertEqual(mod.from_bf16(code), math.copysign(math.inf, value))

    def test_subnormal_rne_by_decoded_distance(self):
        rng = random.Random(23)
        # Include zero and the smallest normal to bracket both extreme cases.
        grid = [mod.from_bf16(code) for code in range(0x0081)]
        for _ in range(200):
            fraction = rng.randrange(1, 1 << 23)
            sign = rng.getrandbits(1)
            word = (sign << 31) | fraction
            magnitude = math.ldexp(fraction, -149)
            upper = bisect_left(grid, magnitude)
            lower = upper - 1
            down = magnitude - grid[lower]
            up = grid[upper] - magnitude
            if down == up:
                nearest = lower if lower % 2 == 0 else upper
            else:
                nearest = lower if down < up else upper
            expected = (sign << 15) | nearest
            self.assertEqual(mod.fp32_bits_to_bf16(word), expected, hex(word))
            self.assertEqual(mod.to_bf16(mod.bits_to_f32(word)), expected, hex(word))

    def test_normal_rne_relative_error_bound(self):
        rng = random.Random(29)
        for _ in range(20_000):
            # Sample every normal exponent, stopping just before RNE overflow.
            magnitude = rng.randrange(0x00800000, 0x7F7F8000)
            word = (rng.getrandbits(1) << 31) | magnitude
            value = mod.bits_to_f32(word)
            rounded = mod.from_bf16(mod.to_bf16(value))
            relative_error = abs(rounded - value) / abs(value)
            self.assertLessEqual(relative_error, 2.0**-8, hex(word))

    def test_finite_infinite_and_nan_classification(self):
        for mode in ("rne", "truncate"):
            for sign in (0, 0x80000000):
                for magnitude in (
                    0x00000000, 0x00000001, 0x007FFFFF, 0x00800000,
                    0x3F818000, 0x7F7F7FFF, 0x7F800000, 0x7F800001,
                    0x7F810000, 0x7FC00000, 0x7FFFFFFF,
                ):
                    word = sign | magnitude
                    value = mod.bits_to_f32(word)
                    decoded = mod.from_bf16(mod.to_bf16(value, rounding=mode))
                    with self.subTest(word=hex(word), mode=mode):
                        self.assertEqual(math.isfinite(decoded), math.isfinite(value))
                        self.assertEqual(math.isinf(decoded), math.isinf(value))
                        self.assertEqual(math.isnan(decoded), math.isnan(value))

                # This finite input changes category only under RNE.
                edge = mod.bits_to_f32(sign | 0x7F7F8000)
                self.assertTrue(math.isfinite(edge))
                rounded = mod.from_bf16(mod.to_bf16(edge, rounding=mode))
                self.assertEqual(math.isinf(rounded), mode == "rne")
                self.assertEqual(math.isfinite(rounded), mode == "truncate")


if __name__ == "__main__":
    unittest.main()
