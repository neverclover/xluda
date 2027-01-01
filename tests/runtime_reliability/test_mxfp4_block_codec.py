"""CPU-only layout, rounding and block tests for the MXFP4 reference."""

import importlib.util
import math
from pathlib import Path
import random
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "mxfp4_block_codec", ROOT / "tools" / "mxfp4_block_codec.py"
)
codec = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(codec)

MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
RAMP = bytes([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]) * 2


class NibbleTests(unittest.TestCase):
    def test_every_byte(self):
        for b in range(256):
            with self.subTest(byte=b):
                codes = [b & 15, b >> 4]
                self.assertEqual(codec.unpack_nibbles(bytes([b])), codes)
                self.assertEqual(codec.unpack_nibbles(bytearray([b])), codes)
                self.assertEqual(codec.pack_nibbles(codes), bytes([b]))

    def test_known_layouts(self):
        self.assertEqual(codec.pack_nibbles([1, 2]), bytes([0x21]))
        self.assertEqual(codec.pack_nibbles([0] * 32), bytes(16))
        self.assertEqual(codec.pack_nibbles([15] * 32), bytes([255]) * 16)
        self.assertEqual(codec.pack_block_payload(list(range(16)) * 2), RAMP)

    def test_random_even_lengths(self):
        rng = random.Random(421)
        for count in [0, 2, 32] + [2 * rng.randrange(256) for _ in range(100)]:
            codes = tuple(rng.randrange(16) for _ in range(count))
            data = codec.pack_nibbles(codes)
            self.assertIsInstance(data, bytes)
            self.assertEqual(len(data), count // 2)
            self.assertEqual(codec.unpack_nibbles(data), list(codes))

    def test_reject_odd_lengths_and_invalid_codes(self):
        for length in (1, 3, 31, 33):
            with self.assertRaises(ValueError):
                codec.pack_nibbles([0] * length)
        for bad in (-1, 16, True, False, 1.0, "0", None):
            with self.subTest(code=bad):
                with self.assertRaises(ValueError):
                    codec.decode_e2m1(bad)
                for pair in ([bad, 0], [0, bad]):
                    with self.assertRaises(ValueError):
                        codec.pack_nibbles(pair)

    def test_reject_non_byte_buffers(self):
        for bad in ("0", [0], None, memoryview(bytes(1))):
            with self.assertRaises(TypeError):
                codec.unpack_nibbles(bad)


class ScalarTests(unittest.TestCase):
    def test_all_e2m1_codes_and_signed_zeros(self):
        self.assertEqual(codec.E2M1_MAX, 6.0)
        expected = MAGNITUDES + tuple(-v for v in MAGNITUDES)
        self.assertEqual(codec.E2M1_LUT, expected)
        self.assertEqual(math.copysign(1.0, codec.E2M1_LUT[8]), -1.0)
        for code, value in enumerate(expected):
            with self.subTest(code=code):
                decoded = codec.decode_e2m1(code)
                self.assertIsInstance(decoded, float)
                self.assertEqual(decoded, value)
                self.assertEqual(math.copysign(1.0, decoded), math.copysign(1.0, value))
                self.assertEqual(codec.encode_e2m1(value), 0 if code == 8 else code)

    def test_midpoints_and_immediate_neighbors(self):
        self.assertEqual(codec.encode_e2m1(0.0), 0)
        self.assertEqual(codec.encode_e2m1(-0.0), 0)
        for code, mid in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)):
            for sign, bit in ((1, 0), (-1, 8)):
                with self.subTest(value=sign * mid):
                    below = math.nextafter(mid, 0.0)
                    above = math.nextafter(mid, math.inf)
                    self.assertEqual(codec.encode_e2m1(sign * below), bit + code)
                    self.assertEqual(codec.encode_e2m1(sign * mid), bit + code)
                    self.assertEqual(codec.encode_e2m1(sign * above), bit + code + 1)

    def test_saturation_both_signs(self):
        for magnitude in (math.nextafter(6.0, math.inf), 7, 1e20, sys.float_info.max):
            self.assertEqual(codec.encode_e2m1(magnitude), 7)
            self.assertEqual(codec.encode_e2m1(-magnitude), 15)

    def test_reject_invalid_scalar_and_block_values(self):
        for bad in (math.nan, math.inf, -math.inf, True, False, None, "1", 1j):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    codec.encode_e2m1(bad)
                with self.assertRaises(ValueError):
                    codec.quantize_block([0] * 31 + [bad])

    def test_all_finite_e8m0_scales(self):
        for b in range(255):
            with self.subTest(byte=b):
                self.assertEqual(codec.decode_e8m0(b), 2.0 ** (b - 127))
                self.assertEqual(codec.encode_e8m0(b - 127), b)

    def test_e8m0_invalid_exponents_and_bytes(self):
        for bad in (-128, 128, True, False, 0.0, "0", None):
            with self.assertRaises(ValueError):
                codec.encode_e8m0(bad)
        for bad in (-1, 255, 256, True, False, 127.0, "127", None):
            with self.assertRaises(ValueError):
                codec.decode_e8m0(bad)


class BlockTests(unittest.TestCase):
    def test_known_block_layout_and_both_decode_paths(self):
        self.assertEqual(codec.BLOCK_SIZE, 32)
        values = [0, 1, 2, 3, 4, 6, 8, 12, -0.25, -1, -2, -3, -4, -6, -8, -12] * 2
        q = codec.quantize_block(values)
        self.assertEqual(q["exponent"], 1)
        self.assertEqual(q["scale_byte"], 128)
        self.assertEqual(q["scale"], 2.0)
        self.assertEqual(q["codes"], list(range(16)) * 2)
        self.assertIsInstance(q["payload"], bytes)
        self.assertEqual(q["payload"], RAMP)
        packed = q["packed_block_bytes"]
        self.assertIsInstance(packed, bytes)
        self.assertEqual(len(packed), 33)
        self.assertEqual(packed, bytes([128]) + RAMP + bytes(16))
        actual = codec.dequantize_block(packed)
        expected = [codec.decode_e2m1(c) * q["scale"] for c in q["codes"]]
        self.assertEqual(actual, expected)
        separate = codec.dequantize_block_payload(q["payload"], q["scale_byte"])
        self.assertEqual(actual, separate)
        self.assertEqual(math.copysign(1.0, actual[8]), -1.0)

    def test_decode_all_codes_at_every_scale(self):
        grid = MAGNITUDES + tuple(-v for v in MAGNITUDES)
        for b in range(255):
            packed = codec.pack_mxfp4_block(bytearray(RAMP), b)
            decoded = codec.dequantize_block(bytearray(packed))
            self.assertEqual(decoded, [v * 2.0 ** (b - 127) for v in grid] * 2)

    def test_zero_block_uses_unit_scale_and_positive_zeros(self):
        q = codec.quantize_block([0.0, -0.0] * 16)
        self.assertEqual(q["exponent"], 0)
        self.assertEqual(q["scale_byte"], 127)
        self.assertEqual(q["scale"], 1.0)
        self.assertEqual(q["codes"], [0] * 32)
        self.assertEqual(q["payload"], bytes(16))
        self.assertEqual(q["packed_block_bytes"], bytes([127]) + bytes(32))
        decoded = codec.dequantize_block(q["packed_block_bytes"])
        self.assertEqual(decoded, [0.0] * 32)
        self.assertTrue(all(math.copysign(1.0, v) == 1.0 for v in decoded))

    def test_scale_transition_at_six(self):
        cases = (
            (math.nextafter(6.0, 0.0), -1, 3.0),
            (6.0, 0, 6.0),
            (math.nextafter(6.0, math.inf), 0, 6.0),
        )
        for peak, exponent, rounded in cases:
            with self.subTest(peak=peak):
                q = codec.quantize_block([peak] * 32)
                self.assertEqual(q["exponent"], exponent)
                decoded = codec.dequantize_block(q["packed_block_bytes"])
                self.assertEqual(decoded, [rounded] * 32)

    def test_floor_scale_can_saturate_beyond_one_step(self):
        q = codec.quantize_block([10, -10, 5, -5] * 8)
        self.assertEqual(q["exponent"], 0)
        self.assertEqual(q["codes"], [7, 15, 6, 14] * 8)
        decoded = codec.dequantize_block(q["packed_block_bytes"])
        self.assertEqual(decoded, [6.0, -6.0, 4.0, -4.0] * 8)
        self.assertGreater(10 - decoded[0], q["scale"])
        self.assertEqual(5 - decoded[2], q["scale"])

    def test_extreme_magnitudes_and_exponent_clamps(self):
        cases = (
            (math.ulp(0.0), -127, 0),
            (1e-50, -127, 0),
            (1e-20, -70, 7),
            (1e20, 63, 7),
            (1e50, 127, 7),
            (sys.float_info.max, 127, 7),
        )
        for peak, exponent, code in cases:
            with self.subTest(peak=peak):
                q = codec.quantize_block([peak, -peak] * 16)
                self.assertEqual(q["exponent"], exponent)
                self.assertEqual(q["scale_byte"], exponent + 127)
                self.assertEqual(q["scale"], 2.0 ** exponent)
                self.assertEqual(q["codes"], [code, code + 8] * 16)
                decoded = codec.dequantize_block(q["packed_block_bytes"])
                self.assertTrue(all(math.isfinite(v) for v in decoded))
                separate = codec.dequantize_block_payload(q["payload"], q["scale_byte"])
                self.assertEqual(decoded, separate)

    def test_random_block_error_and_saturation(self):
        rng = random.Random(2027)
        for index in range(200):
            peak = 10.0 ** rng.uniform(-3, 2)
            values = [peak, -peak] + [rng.uniform(-peak, peak) for _ in range(30)]
            with self.subTest(block=index, peak=peak):
                q = codec.quantize_block(values)
                scale = 2.0 ** math.floor(math.log2(peak / 6.0))
                self.assertEqual(q["scale"], scale)
                self.assertEqual(len(q["payload"]), 16)
                self.assertEqual(len(q["packed_block_bytes"]), 33)
                decoded = codec.dequantize_block(q["packed_block_bytes"])
                expected = [codec.decode_e2m1(c) * scale for c in q["codes"]]
                self.assertEqual(decoded, expected)
                for x, y in zip(values, decoded, strict=True):
                    if abs(x) <= 6.0 * scale:
                        self.assertLessEqual(abs(y - x), scale + 1e-6)
                    else:
                        self.assertEqual(y, math.copysign(6.0 * scale, x))

    def test_reject_wrong_block_sizes(self):
        for length in (0, 2, 31, 33, 34):
            with self.assertRaises(ValueError):
                codec.quantize_block([0] * length)
            with self.assertRaises(ValueError):
                codec.pack_block_payload([0] * length)
        for size in (0, 15, 17, 33):
            with self.assertRaises(ValueError):
                codec.pack_mxfp4_block(bytes(size), 127)
            with self.assertRaises(ValueError):
                codec.dequantize_block_payload(bytes(size), 127)
        for size in (0, 16, 17, 32, 34):
            with self.assertRaises(ValueError):
                codec.dequantize_block(bytes(size))

    def test_reject_invalid_block_scales_and_buffers(self):
        for bad in (-1, 255, 256, False, 1.0):
            with self.assertRaises(ValueError):
                codec.pack_mxfp4_block(bytes(16), bad)
            with self.assertRaises(ValueError):
                codec.dequantize_block_payload(bytes(16), bad)
        with self.assertRaises(ValueError):
            codec.dequantize_block(bytes([255]) + bytes(32))
        with self.assertRaises(TypeError):
            codec.dequantize_block_payload([0] * 16, 127)
        with self.assertRaises(TypeError):
            codec.dequantize_block([0] * 33)


class BoundaryAndStressTests(unittest.TestCase):
    def test_1000_random_nibble_lists(self):
        rng = random.Random(2081)
        lengths = list(range(2, 201, 2)) * 10
        rng.shuffle(lengths)
        for trial, length in enumerate(lengths):
            with self.subTest(trial=trial, length=length):
                codes = [rng.randrange(16) for _ in range(length)]
                packed = codec.pack_nibbles(codes)
                self.assertEqual(len(packed), length // 2)
                self.assertEqual(codec.unpack_nibbles(packed), codes)

    def test_symmetric_midpoints_and_zero_at_multiple_scales(self):
        points = [0.0] + [
            (lo + hi) / 2 for lo, hi in zip(MAGNITUDES, MAGNITUDES[1:])
        ]
        samples = points + [-v for v in points]
        expected = [0, 0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 10, 11, 12, 13, 14]
        for x, code in zip(samples, expected, strict=True):
            with self.subTest(value=x):
                self.assertEqual(codec.encode_e2m1(x), code)
        for exponent in (-127, -3, 4, 127):
            with self.subTest(exponent=exponent):
                scale = 2.0 ** exponent
                values = [x * scale for x in samples] + [6.0 * scale] * 16
                q = codec.quantize_block(values)
                self.assertEqual(q["exponent"], exponent)
                self.assertEqual(q["codes"], expected + [7] * 16)

    def test_uniform_blocks_inside_and_beyond_exponent_limits(self):
        cases = (
            (1e-45, -127, 0, 0.0),
            (6.0 * 2.0 ** -128, -127, 0, 3.0),
            (1e-30, -103, 24, 6.0),
            (1e30, 97, 224, 6.0),
            (6.0 * 2.0 ** 128, 127, 254, 6.0),
            (1e45, 127, 254, 6.0),
        )
        for x, exponent, scale_byte, magnitude in cases:
            with self.subTest(value=x):
                q = codec.quantize_block([x] * 32)
                self.assertEqual(q["exponent"], exponent)
                self.assertEqual(q["scale_byte"], scale_byte)
                decoded = codec.dequantize_block(q["packed_block_bytes"])
                self.assertTrue(all(math.isfinite(v) for v in decoded))
                self.assertEqual(decoded, [magnitude * 2.0 ** exponent] * 32)

    def test_reject_incorrect_payload_and_record_lengths(self):
        for factory in (bytes, bytearray):
            for length in [*range(67), 330]:
                with self.subTest(buffer=factory.__name__, length=length):
                    data = factory(length)
                    if length != 16:
                        with self.assertRaises(ValueError):
                            codec.dequantize_block_payload(data, 127)
                    if length != 33:
                        with self.assertRaises(ValueError):
                            codec.dequantize_block(data)

    def test_ten_records_at_33_byte_intervals(self):
        blocks = []
        for i in range(10):
            scale = 2.0 ** (i - 5)
            values = [0.0] * 30 + [6.0 * scale, -6.0 * scale]
            values[i] = 1.5 * scale
            blocks.append(values)
        data = b"".join(codec.quantize_block(v)["packed_block_bytes"] for v in blocks)
        self.assertEqual(len(data), 330)
        for i, values in enumerate(blocks):
            offset = 33 * i
            with self.subTest(block=i, offset=offset):
                record = data[offset : offset + 33]
                payload = bytearray(16)
                payload[i // 2] = 3 << (4 * (i % 2))
                payload[15] = 0xF7
                self.assertEqual(record, bytes([122 + i]) + payload + bytes(16))
                self.assertEqual(codec.dequantize_block(record), values)

    def test_negative_nonzero_preserves_sign_when_scaling_underflows(self):
        tiny = math.ulp(0.0)
        for exponent in (1, 127):
            with self.subTest(exponent=exponent):
                peak = 6.0 * 2.0 ** exponent
                q = codec.quantize_block([peak, -tiny, tiny, -0.0] * 8)
                self.assertEqual(q["exponent"], exponent)
                self.assertEqual(q["codes"][:4], [7, 8, 0, 0])
                self.assertEqual(q["payload"], bytes([0x87, 0]) * 8)
                decoded = codec.dequantize_block(q["packed_block_bytes"])
                self.assertEqual(decoded, [peak, -0.0, 0.0, 0.0] * 8)
                signs = [math.copysign(1.0, v) for v in decoded]
                self.assertEqual(signs, [1.0, -1.0, 1.0, 1.0] * 8)


if __name__ == "__main__":
    unittest.main()
