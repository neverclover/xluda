"""CPU-only numerical and boundary tests for the local RoPE reference."""

import array
import importlib.util
import math
import random
import struct
import sys
import time
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    "_runtime_reliability_rotary_tables",
    Path(__file__).resolve().parents[2] / "python/cuda_a770/_rotary_tables.py",
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class FrequencyTests(unittest.TestCase):
    def test_default_frequencies_and_angles(self):
        config = mod.RoPEConfig(4)
        self.assertEqual(config.rotary_dim, 4)
        self.assertEqual(config.theta, 10000.0)
        self.assertEqual(config.inv_freq, (1.0, 10000.0 ** -0.5))
        self.assertEqual(config.angle(0, 1), 0.0)
        self.assertEqual(config.angle(37, 0), 37.0)
        self.assertEqual(config.angle(37, 1), 0.37)
        with self.assertRaises(FrozenInstanceError):
            config.theta = 16.0
        with self.assertRaises(IndexError):
            config.angle(-1, 0)
        for i in (-1, 2):
            with self.assertRaises(IndexError):
                config.angle(0, i)

    def test_linear_scales_positions_only(self):
        plain = mod.RoPEConfig(9, 6)
        linear = mod.RoPEConfig(9, 6, scaling_type="linear", scaling_factor=2)
        self.assertEqual(linear.inv_freq, plain.inv_freq)
        self.assertEqual(linear.angle(3, 0), 1.5)
        tables = mod.build_tables(linear, 11)
        self.assertEqual(tables.row(10), mod.build_tables(plain, 6).row(5))
        for i in range(3):
            angle = (7 / 2) * 10000.0 ** (-2 * i / 6)
            self.assertLess(abs(linear.angle(7, i) - angle), 1e-12)
            c, s = tables.get(7, i)
            self.assertLess(abs(c - math.cos(angle)), 1e-6)
            self.assertLess(abs(s - math.sin(angle)), 1e-6)

    def test_ntk_uses_prefix_width_and_preserves_first_frequency(self):
        plain = mod.RoPEConfig(16, 8)
        ntk = mod.RoPEConfig(16, 8, scaling_type="ntk", scaling_factor=8)
        self.assertEqual(ntk.inv_freq[0], 1.0)
        self.assertEqual(ntk.angle(23, 0), 23.0)
        self.assertLess(ntk.inv_freq[-1], plain.inv_freq[-1])
        self.assertAlmostEqual(ntk.inv_freq[-1], plain.inv_freq[-1] / 8, delta=1e-15)
        # For d = 8, factor 8 raises the base by 8**(4/3) = 16.
        tables = mod.build_tables(ntk, 24)
        for i in range(4):
            expected = 160000.0 ** (-i / 4)
            self.assertAlmostEqual(ntk.inv_freq[i], expected, delta=1e-15)
            self.assertLess(abs(ntk.angle(23, i) - 23 * expected), 1e-12)
            c, s = tables.get(23, i)
            self.assertLess(abs(c - math.cos(23 * expected)), 1e-6)
            self.assertLess(abs(s - math.sin(23 * expected)), 1e-6)

    def test_scaling_factor_boundaries(self):
        plain = mod.RoPEConfig(4, scaling_factor=0.5)
        self.assertEqual(plain.angle(7, 0), 7.0)
        self.assertEqual(plain.angle(7, 1), 7 * 0.01)
        linear = mod.RoPEConfig(4, scaling_type="linear", scaling_factor=1)
        self.assertEqual(linear.angle(7, 1), plain.angle(7, 1))
        ntk = mod.RoPEConfig(4, scaling_type="ntk", scaling_factor=0.5)
        self.assertEqual(ntk.inv_freq, (1.0, 0.02))
        with self.assertRaises(ValueError):
            mod.RoPEConfig(4, scaling_type="linear", scaling_factor=0.999)

    def test_bad_dimensions(self):
        for head_dim in (-2, 0, 1, 3, 7):
            with self.subTest(head_dim=head_dim), self.assertRaises(ValueError):
                mod.RoPEConfig(head_dim)
        for d in (-2, 0, 1, 3, 5, 10):
            with self.subTest(d=d), self.assertRaises(ValueError):
                mod.RoPEConfig(8, d)
        for value in (True, False, 4.0, "4"):
            with self.assertRaises(TypeError):
                mod.RoPEConfig(value)
            with self.assertRaises(TypeError):
                mod.RoPEConfig(8, value)
        with self.assertRaises(ValueError):
            mod.RoPEConfig(8, 2, scaling_type="ntk")
        self.assertEqual(mod.RoPEConfig(2).inv_freq, (1.0,))
        self.assertEqual(mod.RoPEConfig(5, 4).rotary_dim, 4)

    def test_bad_scaling_and_theta(self):
        for mode in ("dynamic", "yarn_linear_ramp", "unknown", "NTK", ""):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                mod.RoPEConfig(4, scaling_type=mode)
        for value in (0, -1, math.inf, -math.inf, math.nan):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    mod.RoPEConfig(4, theta=value)
                for mode in ("none", "linear", "ntk"):
                    with self.assertRaises(ValueError):
                        mod.RoPEConfig(4, scaling_type=mode, scaling_factor=value)
        for value in (True, None, "2"):
            with self.assertRaises(TypeError):
                mod.RoPEConfig(4, theta=value)
            with self.assertRaises(TypeError):
                mod.RoPEConfig(4, scaling_factor=value)
        with self.assertRaises(ValueError):
            mod.RoPEConfig(4, scaling_type="ntk", scaling_factor=1e200)


class TableTests(unittest.TestCase):
    def test_position_zero_and_buffer_shapes(self):
        for mode in ("none", "linear", "ntk"):
            config = mod.RoPEConfig(12, 8, scaling_type=mode, scaling_factor=2)
            for dtype in ("float32", "float16"):
                with self.subTest(mode=mode, dtype=dtype):
                    tables = mod.build_tables(config, 7, dtype=dtype)
                    self.assertEqual(tables.dtype, dtype)
                    self.assertEqual(tables.max_seq, 7)
                    self.assertEqual(tables.rotary_dim, 8)
                    self.assertEqual(len(tables.cos), 28)
                    self.assertEqual(len(tables.sin), 28)
                    self.assertEqual(tables.row(0), ([1.0] * 4, [0.0] * 4))
                    self.assertEqual(tables.get(0, 3), (1.0, 0.0))

    def test_float32_flat_offsets_and_unrounded_math(self):
        config = mod.RoPEConfig(16, 10, theta=625.0)
        tables = mod.build_tables(config, 38)
        self.assertEqual(tables.dtype, "float32")
        for buf in (tables.cos, tables.sin):
            self.assertIsInstance(buf, array.array)
            self.assertEqual(buf.typecode, "f")
            self.assertEqual(buf.itemsize, 4)
        for pos in (0, 1, 2, 13, 37):
            cos, sin = tables.row(pos)
            for i in range(5):
                reference = pos * 625.0 ** (-2 * i / 10)
                angle = config.angle(pos, i)
                c, s = math.cos(reference), math.sin(reference)
                self.assertLess(abs(math.cos(angle) - c), 1e-12)
                self.assertLess(abs(math.sin(angle) - s), 1e-12)
                self.assertLess(abs(cos[i] - c), 1e-6)
                self.assertLess(abs(sin[i] - s), 1e-6)
                idx = pos * 5 + i
                rounded = struct.unpack("<ff", struct.pack("<ff", c, s))
                self.assertEqual((tables.cos[idx], tables.sin[idx]), rounded)
                self.assertEqual(tables.get(pos, i), rounded)
                self.assertEqual((cos[i], sin[i]), rounded)

    def test_float16_ieee_rounding_including_subnormals(self):
        config = mod.RoPEConfig(4, theta=1e12)
        tables = mod.build_tables(config, 11, dtype="float16")
        for buf in (tables.cos, tables.sin):
            if "e" in array.typecodes:
                self.assertIsInstance(buf, array.array)
                self.assertEqual(buf.typecode, "e")
            else:
                self.assertIsInstance(buf, list)
        self.assertGreater(tables.get(1, 1)[1], 0.0)
        self.assertLess(tables.get(1, 1)[1], 2.0 ** -14)
        for pos in range(11):
            for i, angle in enumerate((pos, pos * 1e-6)):
                expected = tuple(
                    struct.unpack("<e", struct.pack("<e", x))[0]
                    for x in (math.cos(angle), math.sin(angle))
                )
                self.assertEqual(tables.get(pos, i), expected)
                self.assertEqual(tables.cos[pos * 2 + i], expected[0])
                self.assertEqual(tables.sin[pos * 2 + i], expected[1])

    def test_row_is_an_independent_copy(self):
        for dtype in ("float32", "float16"):
            tables = mod.build_tables(mod.RoPEConfig(4), 2, dtype=dtype)
            c, s = tables.row(1)
            self.assertIsInstance(c, list)
            self.assertIsInstance(s, list)
            original = tables.get(1, 0)
            c[0], s[0] = 7, 8
            self.assertEqual(tables.get(1, 0), original)
            self.assertEqual(tables.row(0), ([1.0, 1.0], [0.0, 0.0]))

    def test_table_bounds_and_invalid_inputs(self):
        config = mod.RoPEConfig(4)
        tables = mod.build_tables(config, 3)
        for pos in (-1, 3):
            with self.assertRaises(IndexError):
                tables.row(pos)
            with self.assertRaises(IndexError):
                tables.get(pos, 0)
        for i in (-1, 2):
            with self.assertRaises(IndexError):
                tables.get(1, i)
        for value in (True, 1.0, "1"):
            with self.assertRaises(TypeError):
                tables.row(value)
            with self.assertRaises(TypeError):
                tables.get(0, value)
            with self.assertRaises(TypeError):
                mod.build_tables(config, value)
        for size in (-10, -1, 0):
            with self.assertRaises(ValueError):
                mod.build_tables(config, size)
        for dtype in ("float64", "bf16", "f", ""):
            with self.assertRaises(ValueError):
                mod.build_tables(config, 3, dtype=dtype)
        with self.assertRaises(TypeError):
            mod.build_tables(None, 1)
        with self.assertRaises(ValueError):
            mod.RotaryTables([1.0], [], 2, 1, "float16")


class RotationTests(unittest.TestCase):
    def test_counterclockwise_quarter_turn(self):
        self.assertEqual(mod.apply_rope_half_split([3, 4], [0], [1]), [-4, 3])
        self.assertEqual(mod.apply_rope_interleaved([3, 4], [0], [1]), [-4, 3])
        vec = [3, 5, 4, 12]
        c, s = [0, 1], [1, 0]
        self.assertEqual(mod.apply_rope_half_split(vec, c, s), [-4, 5, 3, 12])
        self.assertEqual(mod.apply_rope_interleaved(vec, c, s), [-5, 3, 4, 12])
        self.assertEqual(vec, [3, 5, 4, 12])

    def test_partial_prefix_and_exact_tail(self):
        vec = [3.0, 5.0, 4.0, 12.0, -0.0, 1e-100, -7.25, 1e100]
        before = vec.copy()
        c, s = [0.0, 0.0], [1.0, 1.0]
        split = mod.apply_rope_half_split(vec, c, s, rotary_dim=4)
        inter = mod.apply_rope_interleaved(vec, c, s)
        self.assertEqual(split[:4], [-4, -12, 3, 5])
        self.assertEqual(inter[:4], [-5, 3, -12, 4])
        config = mod.RoPEConfig(8, 4, scaling_type="linear", scaling_factor=3)
        scaled = mod.rotate_complex_half([vec], mod.build_tables(config, 5), [4])[0]
        for out in (split, inter, scaled):
            self.assertEqual(len(out), 8)
            self.assertEqual(struct.pack("<4d", *out[4:]), struct.pack("<4d", *before[4:]))
        self.assertEqual(vec, before)

    def test_layout_equivalence_50_random_dimensions(self):
        rng = random.Random(2027)
        max_error = 0.0
        for width in rng.sample(range(4, 160), 50):
            half = rng.randint(1, width // 2)
            d = 2 * half
            vec = [rng.uniform(-5, 5) for _ in range(width)]
            pairs = list(zip(vec[:half], vec[half:d]))
            inter = [x for pair in pairs for x in pair] + vec[d:]
            angles = [rng.uniform(-math.pi, math.pi) for _ in range(half)]
            c = [math.cos(a) for a in angles]
            s = [math.sin(a) for a in angles]
            split_out = mod.apply_rope_half_split(vec, c, s, rotary_dim=d)
            inter_out = mod.apply_rope_interleaved(inter, c, s, rotary_dim=d)
            reordered = inter_out[:d:2] + inter_out[1:d:2] + inter_out[d:]
            with self.subTest(width=width, rotary_dim=d):
                self.assertEqual(len(split_out), width)
                self.assertEqual(split_out, reordered)
                self.assertEqual(split_out[d:], vec[d:])
                for i, pair in enumerate(pairs):
                    expected = complex(*pair) * complex(c[i], s[i])
                    actual = complex(split_out[i], split_out[i + half])
                    self.assertLess(abs(actual - expected), 1e-12)
                max_error = max(max_error, max(abs(a - b) for a, b in zip(split_out, reordered)))
        self.assertLess(max_error, 1e-5)

    def test_invalid_rotation_shapes(self):
        for rotate in (mod.apply_rope_half_split, mod.apply_rope_interleaved):
            with self.assertRaises(ValueError):
                rotate([1, 2], [], [])
            with self.assertRaises(ValueError):
                rotate([1, 2], [1], [0, 0])
            with self.assertRaises(ValueError):
                rotate([1, 2, 3], [1, 1], [0, 0])
            for d in (-2, 0, 1, 3, 4):
                with self.assertRaises(ValueError):
                    rotate([1, 2, 3, 4], [1], [0], rotary_dim=d)
            with self.assertRaises(TypeError):
                rotate([1, 2], [1], [0], rotary_dim=2.0)

    def test_batch_reordered_repeated_positions_and_no_mutation(self):
        tables = mod.build_tables(mod.RoPEConfig(5, 4), 4)
        vectors = [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [-2, 0, 4, 5, 6]]
        before = [row.copy() for row in vectors]
        positions = [3, 0, 3]
        for interleaved, rotate in (
            (False, mod.apply_rope_half_split),
            (True, mod.apply_rope_interleaved),
        ):
            result = mod.rotate_complex_half(vectors, tables, positions, interleaved=interleaved)
            self.assertEqual(len(result), 3)
            self.assertEqual(result[0], rotate(before[0], *tables.row(3)))
            self.assertEqual(result[1], before[1])
            self.assertEqual(result[2], rotate(before[2], *tables.row(3)))
            result[1][0] = 999
            self.assertEqual(vectors, before)
            self.assertEqual(positions, [3, 0, 3])
        self.assertEqual(mod.rotate_complex_half([], tables, []), [])

    def test_batch_rejects_bad_positions_and_shapes(self):
        tables = mod.build_tables(mod.RoPEConfig(4), 3)
        vec = [1, 2, 3, 4]
        for pos in (-1, 3):
            with self.assertRaises(IndexError):
                mod.rotate_complex_half([vec, vec], tables, [1, pos])
        with self.assertRaises(TypeError):
            mod.rotate_complex_half([vec], tables, [1.0])
        with self.assertRaises(ValueError):
            mod.rotate_complex_half([vec], tables, [])
        with self.assertRaises(ValueError):
            mod.rotate_complex_half([], tables, [1])
        with self.assertRaises(ValueError):
            mod.rotate_complex_half([vec[:3]], tables, [1])
        with self.assertRaises(ValueError):
            mod.rotate_complex_half([vec, vec + [5]], tables, [1, 2])


class BoundaryAndStressTests(unittest.TestCase):
    def test_float16_storage_and_maximum_absolute_error(self):
        max_seq, half = 1025, 16
        config = mod.RoPEConfig(64, rotary_dim=2 * half)
        tables = mod.build_tables(config, max_seq, dtype="float16")
        self.assertEqual(tables.dtype, "float16")
        frequencies = [10000.0 ** (-i / half) for i in range(half)]
        for buf, trig in ((tables.cos, math.cos), (tables.sin, math.sin)):
            with self.subTest(component=trig.__name__):
                self.assertEqual(len(buf), max_seq * half)
                if "e" in array.typecodes:
                    self.assertIsInstance(buf, array.array)
                    self.assertEqual(buf.typecode, "e")
                    self.assertEqual(buf.itemsize, 2)
                else:
                    self.assertIsInstance(buf, list)
                    self.assertIsInstance(buf[0], float)
                self.assertEqual(sum(map(math.isfinite, buf)), max_seq * half)
                max_error = max(
                    abs(buf[pos * half + i] - trig(pos * freq))
                    for pos in range(max_seq)
                    for i, freq in enumerate(frequencies)
                )
                self.assertLessEqual(max_error, 5e-4)

    def test_nonmonotonic_positions_select_exact_rows(self):
        rng = random.Random(571)
        positions = [5, 0, 99, 2] + rng.sample(range(1, 99), 28)
        tables = mod.build_tables(mod.RoPEConfig(9, 8), 100)
        # Real-only input pairs expose the chosen cosine and sine directly.
        for interleaved in (False, True):
            vectors, expected = [], []
            for n, pos in enumerate(positions, start=1):
                amplitude = float(n)
                start = pos * 4
                c = [amplitude * x for x in tables.cos[start:start + 4]]
                s = [amplitude * x for x in tables.sin[start:start + 4]]
                if interleaved:
                    prefix = [amplitude, 0.0] * 4
                    rotated = [x for pair in zip(c, s) for x in pair]
                else:
                    prefix = [amplitude] * 4 + [0.0] * 4
                    rotated = c + s
                vectors.append(prefix + [-amplitude])
                expected.append(rotated + [-amplitude])
            result = mod.rotate_complex_half(vectors, tables, positions, interleaved=interleaved)
            self.assertEqual(result, expected)

    def test_negative_and_out_of_range_indices_never_wrap(self):
        for dtype in ("float32", "float16"):
            tables = mod.build_tables(mod.RoPEConfig(6), 4, dtype=dtype)
            self.assertEqual(tables.get(0, 0), (1.0, 0.0))
            self.assertEqual(tables.get(3, 2), (tables.cos[11], tables.sin[11]))
            for pos in (-1, -2, -4, -5, 4, 5):
                with self.subTest(dtype=dtype, pos=pos):
                    with self.assertRaises(IndexError):
                        tables.row(pos)
                    with self.assertRaises(IndexError):
                        tables.get(pos, 2)
            # Every flat offset below would be valid in an adjacent row.
            for i in (-3, -1, 3, 5):
                with self.subTest(dtype=dtype, i=i), self.assertRaises(IndexError):
                    tables.get(1, i)

    def test_large_float32_table_time_memory_and_samples(self):
        max_seq, half = 32768, 32
        config = mod.RoPEConfig(2 * half)
        start = time.perf_counter()
        tables = mod.build_tables(config, max_seq, dtype="float32")
        elapsed = time.perf_counter() - start
        self.assertLess(elapsed, 1.5)

        # Two 4 MiB buffers plus at most 1 MiB for headers and spare capacity.
        buffers = (tables.cos, tables.sin)
        for buf in buffers:
            self.assertEqual(len(buf), max_seq * half)
            self.assertEqual(memoryview(buf).nbytes, 4 * max_seq * half)
        self.assertLessEqual(sum(map(sys.getsizeof, buffers)), 9 * 1024 ** 2)

        rng = random.Random(452)
        positions = rng.sample(range(1, max_seq - 1), 20)
        for pos, i in zip(positions, rng.sample(range(half), 20)):
            with self.subTest(pos=pos, i=i):
                angle = pos * 10000.0 ** (-i / half)
                c, s = tables.get(pos, i)
                self.assertLess(abs(c - math.cos(angle)), 1e-6)
                self.assertLess(abs(s - math.sin(angle)), 1e-6)

    def test_linear_and_ntk_frequency_and_wavelength_scaling(self):
        half = 5
        plain = mod.RoPEConfig(16, 2 * half)
        for mode in ("linear", "ntk"):
            previous = None
            for factor in (1.0, 2.0, 8.0):
                config = mod.RoPEConfig(16, 2 * half, scaling_type=mode, scaling_factor=factor)
                # Angle per position includes the linear position divisor.
                rates = [config.angle(1, i) for i in range(half)]
                if mode == "linear":
                    self.assertEqual(config.inv_freq, plain.inv_freq)
                else:
                    self.assertEqual(rates[0], 1.0)
                for i, rate in enumerate(rates):
                    with self.subTest(mode=mode, factor=factor, i=i):
                        if i > 0:
                            self.assertLess(rate, rates[i - 1])
                        if previous is not None and (mode == "linear" or i > 0):
                            self.assertLess(rate, previous[i])
                        # The ratio of wavelengths is the inverse ratio of rates.
                        stretch = factor if mode == "linear" else factor ** (i / (half - 1))
                        self.assertAlmostEqual(plain.inv_freq[i] / rate, stretch, delta=1e-12)
                self.assertAlmostEqual(
                    config.angle(int(13 * factor), half - 1),
                    plain.angle(13, half - 1),
                    delta=1e-15,
                )
                previous = rates

        # For d = 4 and theta = 1/factor the effective base is exactly factor,
        # even when factor squared would overflow or underflow a Python float.
        for exponent in (-600, 600):
            with self.subTest(exponent=exponent):
                config = mod.RoPEConfig(
                    4, theta=2.0 ** -exponent, scaling_type="ntk", scaling_factor=2.0 ** exponent
                )
                self.assertEqual(config.inv_freq, (1.0, 2.0 ** (-exponent // 2)))


if __name__ == "__main__":
    unittest.main()
