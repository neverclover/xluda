"""CPU-only numerical checks for the local weight quantization reference."""

import importlib.util
import math
import random
import sys
import time
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    "_runtime_reliability_quant_calib",
    Path(__file__).resolve().parents[2] / "python/cuda_a770/_quant_calib.py",
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class SymmetricTests(unittest.TestCase):
    def test_round_half_away(self):
        ties = [0.5, 1.5, 2.5, -0.5, -1.5, -2.5]
        self.assertEqual([mod.round_half_away(x) for x in ties], [1, 2, 3, -1, -2, -3])
        self.assertEqual(mod.round_half_away(2.5), 3)
        self.assertEqual(round(2.5), 2)
        self.assertEqual(mod.round_half_away(-0.0), 0)
        self.assertEqual(mod.round_half_away(-2.49), -2)
        self.assertEqual(mod.round_half_away(2.51), 3)
        self.assertIs(type(mod.round_half_away(1.0)), int)

    def test_nonfinite_values(self):
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    mod.round_half_away(bad)
                with self.assertRaises(ValueError):
                    mod.quantize_symmetric([bad], max_scale=1.0)
                with self.assertRaises(ValueError):
                    mod.quantize_per_group([0.0, 1.0, bad], 2)
                with self.assertRaises(ValueError):
                    mod.calibrate_absmax_clip([bad, 1.0], 50.0)
                with self.assertRaises(ValueError):
                    mod.evaluate_quant_error([bad], [0.0])
                with self.assertRaises(ValueError):
                    mod.evaluate_quant_error([0.0], [bad])

    def test_invalid_bits_and_explicit_scale(self):
        for bits in (1, 17, 8.0, True, "4"):
            with self.subTest(bits=bits):
                with self.assertRaises(ValueError):
                    mod.quantize_symmetric([], bits)
                with self.assertRaises(ValueError):
                    mod.quantize_per_group([], 2, bits)
        for bad in (0.0, -0.5, math.inf, -math.inf, math.nan):
            with self.subTest(max_scale=bad):
                with self.assertRaises(ValueError):
                    mod.quantize_symmetric([], max_scale=bad)

    def test_empty_and_all_zero(self):
        empty = mod.quantize_symmetric([])
        self.assertEqual(empty, mod.SymQuantResult([], 1.0, 8))
        self.assertEqual(mod.dequantize_symmetric(empty), [])
        zeros = mod.quantize_symmetric([0.0, -0.0, 0.0], 4)
        self.assertEqual(zeros.codes, [0, 0, 0])
        self.assertEqual(zeros.scale, 1.0)
        self.assertEqual(mod.dequantize_symmetric(zeros), [0.0, 0.0, 0.0])
        self.assertEqual(mod.quantize_symmetric([], max_scale=0.25).scale, 0.25)
        self.assertEqual(mod.quantize_symmetric([0], max_scale=0.5).scale, 0.5)
        with self.assertRaises(FrozenInstanceError):
            zeros.bits = 8

    def test_explicit_step_and_saturation(self):
        weights = [-1000.0, -1.25, -0.25, 0.0, 0.25, 1.25, 1000.0]
        result = mod.quantize_symmetric(weights, 4, max_scale=0.5)
        self.assertEqual(result.bits, 4)
        self.assertEqual(result.scale, 0.5)
        self.assertEqual(result.codes, [-7, -3, -1, 0, 1, 3, 7])
        self.assertEqual(
            mod.dequantize_symmetric(result), [-3.5, -1.5, -0.5, 0.0, 0.5, 1.5, 3.5]
        )
        tiny = mod.quantize_symmetric([-1e300, 1e300], max_scale=1e-200)
        self.assertEqual(tiny.codes, [-127, 127])

    def test_symmetric_ranges_and_half_step(self):
        weights = (-9.0, -4.5, -0.02, 0.0, 0.33, 4.5, 9.0)
        for bits, limit in ((2, 1), (4, 7), (8, 127), (16, 32767)):
            with self.subTest(bits=bits):
                result = mod.quantize_symmetric(weights, bits)
                self.assertEqual(result.scale, 9.0 / limit)
                self.assertEqual(min(result.codes), -limit)
                self.assertEqual(max(result.codes), limit)
                self.assertEqual(result.codes[3], 0)
                for orig, deq in zip(weights, mod.dequantize_symmetric(result), strict=True):
                    self.assertIs(type(deq), float)
                    self.assertLessEqual(abs(orig - deq), 0.5 * result.scale + 1e-9)
                clipped = mod.quantize_symmetric([-1e9, 1e9], bits, max_scale=0.125)
                self.assertEqual(clipped.codes, [-limit, limit])


class GroupTests(unittest.TestCase):
    def test_group_size_and_empty_input(self):
        for size in (0, -1, 1.5, 2.0, True, "2"):
            with self.subTest(group_size=size):
                with self.assertRaises(ValueError):
                    mod.quantize_per_group([], size)
        for symmetric in (False, True):
            empty = mod.quantize_per_group([], 3, symmetric=symmetric)
            self.assertEqual(empty, mod.GroupQuantResult([], [], [], 3, 8))
            self.assertEqual(mod.dequantize_per_group(empty), [])

    def test_exact_constant_groups_and_singletons(self):
        weights = [3.25] * 3 + [-1.125] * 3 + [math.pi]
        result = mod.quantize_per_group(weights, 3, bits=4)
        self.assertEqual(result.scales, [1.0, 1.0, 1.0])
        self.assertEqual(result.zero_points, [-3.25, 1.125, -math.pi])
        self.assertEqual(result.codes, [0] * 7)
        decoded = mod.dequantize_per_group(result)
        self.assertEqual(decoded, weights)
        for orig, deq in zip(weights, decoded, strict=True):
            self.assertLessEqual(abs(orig - deq), 1e-12)
        singles = mod.quantize_per_group(weights, 1)
        self.assertEqual(singles.scales, [1.0] * 7)
        self.assertEqual(mod.dequantize_per_group(singles), weights)
        with self.assertRaises(FrozenInstanceError):
            result.group_size = 1

    def test_affine_zero_point_and_rounding_order(self):
        # For -1.25 the shifted value is 2.5. Rounding before adding 5
        # would instead give -3 + 5 = 2. The short group has zp_real = 2.5.
        weights = [-2.5, -1.25, 0.25, 5.0, -5.0, 25.0]
        result = mod.quantize_per_group(weights, 4, bits=4)
        self.assertEqual(result.group_size, 4)
        self.assertEqual(result.bits, 4)
        self.assertEqual(result.scales, [0.5, 2.0])
        self.assertEqual(result.zero_points, [5, 3])
        self.assertEqual(result.codes, [0, 3, 6, 15, 1, 15])
        self.assertEqual(
            mod.dequantize_per_group(result), [-2.5, -1.0, 0.5, 5.0, -4.0, 24.0]
        )

    def test_affine_half_step_and_ranges(self):
        weights = [-7.2, -2.3, 0.1, 0.7, 3.18, -3.7, -1.0, 0, 2.8, 3.71, -0.406, 0.9]
        for bits, limit in ((2, 3), (4, 15), (8, 255), (16, 65535)):
            with self.subTest(bits=bits):
                result = mod.quantize_per_group(weights, 5, bits)
                self.assertEqual(len(result.scales), 3)
                self.assertEqual(len(result.zero_points), 3)
                for g, zp in enumerate(result.zero_points):
                    group = weights[5 * g : 5 * (g + 1)]
                    self.assertEqual(result.scales[g], (max(group) - min(group)) / limit)
                    self.assertIs(type(zp), int)
                    self.assertGreaterEqual(zp, 0)
                    self.assertLessEqual(zp, limit)
                decoded = mod.dequantize_per_group(result)
                for i, (orig, deq) in enumerate(zip(weights, decoded, strict=True)):
                    self.assertIs(type(result.codes[i]), int)
                    self.assertGreaterEqual(result.codes[i], 0)
                    self.assertLessEqual(result.codes[i], limit)
                    scale = result.scales[i // 5]
                    self.assertLessEqual(abs(orig - deq), 0.5 * scale + 1e-9)

    def test_one_sided_groups_saturate(self):
        result = mod.quantize_per_group([2.0, 17.0, -17.0, -2.0], 2, bits=4)
        self.assertEqual(result.scales, [1.0, 1.0])
        self.assertEqual(result.zero_points, [0, 15])
        self.assertEqual(result.codes, [2, 15, 0, 13])
        self.assertEqual(mod.dequantize_per_group(result), [2.0, 15.0, -15.0, -2.0])

    def test_extreme_group_spans(self):
        result = mod.quantize_per_group([-1e308, 0.0, 1e308], 3, bits=4)
        self.assertEqual(result.scales, [2 * (1e308 / 15)])
        self.assertEqual(result.zero_points, [8])
        self.assertEqual(result.codes, [1, 8, 15])
        smallest = math.ulp(0.0)
        with self.assertRaises(ValueError):
            mod.quantize_per_group([0.0, smallest], 2)
        with self.assertRaises(ValueError):
            mod.quantize_symmetric([smallest])

    def test_symmetric_groups_with_zero_and_short_tail(self):
        weights = [-7.0, -2.5, 1.0, 0.0, 0.0, 0.0, 14.0, -5.0]
        result = mod.quantize_per_group(weights, 3, bits=4, symmetric=True)
        self.assertEqual(result.scales, [1.0, 1.0, 2.0])
        self.assertEqual(result.zero_points, [0, 0, 0])
        self.assertEqual(result.codes, [-7, -3, 1, 0, 0, 0, 7, -3])
        decoded = mod.dequantize_per_group(result)
        self.assertEqual(decoded, [-7.0, -3.0, 1.0, 0.0, 0.0, 0.0, 14.0, -6.0])
        for i, (orig, deq) in enumerate(zip(weights, decoded, strict=True)):
            self.assertLessEqual(abs(orig - deq), 0.5 * result.scales[i // 3] + 1e-9)


class CalibrationTests(unittest.TestCase):
    def test_linear_percentiles_of_magnitudes(self):
        weights = [0, 1, 2, 3, 4]
        self.assertEqual(mod.calibrate_absmax_clip(weights, 50.0), 2.0)
        self.assertEqual(mod.calibrate_absmax_clip(weights, 75.0), 3.0)
        self.assertAlmostEqual(mod.calibrate_absmax_clip(weights, 90.0), 3.6, delta=1e-12)
        signed = [-4.0, 1.0, -2.0, 0.0, 3.0]
        self.assertEqual(mod.calibrate_absmax_clip(signed, 100.0), max(map(abs, signed)))
        self.assertAlmostEqual(mod.calibrate_absmax_clip(signed, 90.0), 3.6, delta=1e-12)
        self.assertEqual(signed, [-4.0, 1.0, -2.0, 0.0, 3.0])
        self.assertEqual(mod.calibrate_absmax_clip([-3.25], 99.0), 3.25)
        self.assertEqual(mod.calibrate_absmax_clip([0.0, 0.0], 50.0), 0.0)

    def test_invalid_percentile_and_empty_calibration(self):
        for percentile in (49.999, 100.001, math.nan, -math.inf, math.inf):
            with self.subTest(percentile=percentile):
                with self.assertRaises(ValueError):
                    mod.calibrate_absmax_clip([1.0], percentile)
        with self.assertRaises(ValueError):
            mod.calibrate_absmax_clip([], 100.0)

    def test_error_and_signal_power(self):
        metrics = mod.evaluate_quant_error([1.0, 2.0, 3.0], [1.0, 1.0, 5.0])
        self.assertEqual(metrics["mse"], 5.0 / 3.0)
        self.assertEqual(metrics["mae"], 1.0)
        self.assertEqual(metrics["max_abs_err"], 2.0)
        self.assertAlmostEqual(metrics["snr_db"], 10 * math.log10(14 / 5), delta=1e-12)
        dc = mod.evaluate_quant_error([3.0, 3.0], [2.0, 2.0])
        self.assertAlmostEqual(dc["snr_db"], 10 * math.log10(9), delta=1e-12)
        wide = mod.evaluate_quant_error([1e150, 1e-150], [1e150, 0.0])
        self.assertAlmostEqual(wide["snr_db"], 6000.0, delta=1e-12)

    def test_silence_and_lossless_error(self):
        perfect = {"mse": 0.0, "mae": 0.0, "max_abs_err": 0.0, "snr_db": math.inf}
        self.assertEqual(mod.evaluate_quant_error([1.0, -2.0], [1.0, -2.0]), perfect)
        self.assertEqual(mod.evaluate_quant_error([0.0], [0.0]), perfect)
        noisy = mod.evaluate_quant_error([0.0, 0.0], [1.0, -2.0])
        self.assertEqual(noisy["snr_db"], -math.inf)
        self.assertEqual(noisy["mse"], 2.5)
        self.assertEqual(noisy["mae"], 1.5)
        self.assertEqual(noisy["max_abs_err"], 2.0)
        with self.assertRaises(ValueError):
            mod.evaluate_quant_error([1.0], [1.0, 0.0])
        with self.assertRaises(ValueError):
            mod.evaluate_quant_error([], [])

    def test_power_and_error_sums_near_float_limit(self):
        large = mod.evaluate_quant_error([1e154] * 3, [0.0] * 3)
        self.assertEqual(large["mse"], 1e154 * 1e154)
        self.assertEqual(large["mae"], 1e154)
        self.assertAlmostEqual(large["snr_db"], 0.0, delta=1e-12)
        huge = mod.evaluate_quant_error([1e308] * 2, [0.0] * 2)
        self.assertEqual(huge["mse"], math.inf)
        self.assertEqual(huge["mae"], 1e308)
        self.assertAlmostEqual(huge["snr_db"], 0.0, delta=1e-12)
        equal_power = mod.evaluate_quant_error([1e308, 0.0], [1e308, -1e308])
        self.assertEqual(equal_power["snr_db"], 0.0)
        opposite = mod.evaluate_quant_error([1e308, 0.0], [-1e308, 0.0])
        self.assertEqual(opposite["max_abs_err"], math.inf)
        self.assertEqual(opposite["mae"], 1e308)
        self.assertAlmostEqual(opposite["snr_db"], -10 * math.log10(4), delta=1e-12)

    def test_clipping_improves_normal_weights_with_one_outlier(self):
        rng = random.Random(2025)
        normal = [rng.gauss(0.0, 1.0) for _ in range(2048)]
        weights = normal + [1000.0]
        clip = mod.calibrate_absmax_clip(weights, 99.0)
        self.assertGreater(clip, 0.0)
        self.assertLess(clip, max(map(abs, weights)))
        full = mod.quantize_symmetric(weights, bits=8)
        clipped = mod.quantize_symmetric(weights, bits=8, max_scale=clip / 127)
        self.assertEqual(full.scale, 1000.0 / 127)
        self.assertEqual(clipped.scale, clip / 127)
        self.assertEqual(clipped.codes[-1], 127)
        baseline = mod.dequantize_symmetric(full)[:-1]
        calibrated = mod.dequantize_symmetric(clipped)[:-1]
        self.assertLess(
            mod.evaluate_quant_error(normal, calibrated)["mse"],
            mod.evaluate_quant_error(normal, baseline)["mse"],
        )


class BoundaryAndStressTests(unittest.TestCase):
    def test_randomized_group_ranges_and_half_step(self):
        rng = random.Random(7319)
        for length in rng.sample(range(1, 201), 200):
            size = 7 if length == 53 else rng.choice((2, 3, 5, 7, 16, 32))
            weights = [rng.uniform(-50.0, 50.0) for _ in range(length)]
            # Make each nonconstant interval contain zero. Strictly one-sided
            # saturation has its own test and a different error bound.
            for start in range(0, length - 1, size):
                weights[start] = -abs(weights[start])
                weights[start + 1] = abs(weights[start + 1])
            for bits in (2, 4, 8, 12):
                for symmetric in (False, True):
                    with self.subTest(n=length, size=size, bits=bits, symmetric=symmetric):
                        result = mod.quantize_per_group(
                            weights, size, bits, symmetric=symmetric
                        )
                        decoded = mod.dequantize_per_group(result)
                        upper = (1 << (bits - 1 if symmetric else bits)) - 1
                        lower = -upper if symmetric else 0
                        count = (length + size - 1) // size
                        self.assertEqual(len(result.scales), count)
                        self.assertEqual(len(result.zero_points), count)
                        for g, scale in enumerate(result.scales):
                            group = weights[g * size : (g + 1) * size]
                            if symmetric:
                                span = max(map(abs, group))
                                self.assertEqual(result.zero_points[g], 0)
                            else:
                                span = max(group) - min(group)
                            self.assertEqual(scale, span / upper if span else 1.0)
                        triples = zip(weights, result.codes, decoded, strict=True)
                        for i, (orig, code, deq) in enumerate(triples):
                            self.assertIs(type(code), int)
                            self.assertGreaterEqual(code, lower)
                            self.assertLessEqual(code, upper)
                            step = result.scales[i // size]
                            self.assertLessEqual(abs(orig - deq), 0.5 * step + 1e-9)

    def test_negative_rounding_and_integral_floats(self):
        # At 2**52 adjacent floats are integers, so adding 0.5 can itself
        # round an already integral odd value to the next even integer.
        odd = 2**52 + 1
        for value, expected in (
            (3.0, 3), (-3.0, -3), (-0.0, 0), (-0.125, 0), (-3.5, -4),
            (math.nextafter(-3.5, 0.0), -3), (math.nextafter(-3.5, -math.inf), -4),
            (math.nextafter(-0.5, 0.0), 0), (math.nextafter(0.5, 0.0), 0),
            (float(odd), odd), (-float(odd), -odd),
        ):
            with self.subTest(value=value):
                rounded = mod.round_half_away(value)
                self.assertIs(type(rounded), int)
                self.assertEqual(rounded, expected)
        below = math.nextafter(0.5, 0.0)
        signed = mod.quantize_symmetric([-0.5, -below, below, 0.5], max_scale=1.0)
        self.assertEqual(signed.codes, [-1, 0, 0, 1])
        affine = mod.quantize_per_group([0.0, below, 0.5, 3.0], 4, bits=2)
        self.assertEqual(affine.codes, [0, 0, 1, 3])

    def test_invalid_parameter_matrix(self):
        weights = [-2.5, 0.0, 1.0]
        for bits in (1, 17, 3.5, True, False):
            with self.subTest(bits=bits):
                with self.assertRaises(ValueError):
                    mod.quantize_symmetric(weights, bits)
                for symmetric in (False, True):
                    with self.assertRaises(ValueError):
                        mod.quantize_per_group(weights, 2, bits, symmetric=symmetric)
        for size in (0, -2, 3.5, True, False):
            with self.subTest(group_size=size):
                with self.assertRaises(ValueError):
                    mod.quantize_per_group(weights, size)
        for percentile in (49.9, 100.1):
            with self.subTest(percentile=percentile):
                with self.assertRaises(ValueError):
                    mod.calibrate_absmax_clip(weights, percentile)
        with self.assertRaises(ValueError):
            mod.calibrate_absmax_clip([], 99.0)
        with self.assertRaises(TypeError):
            mod.calibrate_absmax_clip(weights, "99.0")

    def test_100000_weight_round_trip_time(self):
        rng = random.Random(419)
        weights = [rng.uniform(-1.0, 1.0) for _ in range(100_000)]
        start = time.perf_counter()
        signed = mod.quantize_symmetric(weights, bits=8)
        signed_values = mod.dequantize_symmetric(signed)
        grouped = mod.quantize_per_group(weights, group_size=64, bits=4)
        grouped_values = mod.dequantize_per_group(grouped)
        elapsed = time.perf_counter() - start
        self.assertLess(elapsed, 2.5)
        self.assertEqual(len(signed_values), 100_000)
        self.assertEqual(len(grouped_values), 100_000)
        self.assertEqual(len(grouped.scales), 1563)
        for i in (0, 63, 64, 99_999):
            self.assertLessEqual(abs(weights[i] - signed_values[i]), 0.5 * signed.scale + 1e-9)
            step = grouped.scales[i // 64]
            self.assertLessEqual(abs(weights[i] - grouped_values[i]), 0.5 * step + 1e-9)

    def test_dequantization_leaves_result_lists_unchanged(self):
        weights = [-3.0, 0.25, 4.5, 3.25, 3.25]
        signed = mod.quantize_symmetric(weights, bits=4)
        codes = signed.codes.copy()
        restored = mod.dequantize_symmetric(signed)
        self.assertEqual(signed.codes, codes)
        self.assertIsNot(restored, signed.codes)
        restored[0] = 999.0
        self.assertEqual(signed.codes, codes)
        self.assertEqual(mod.dequantize_symmetric(signed)[0], codes[0] * signed.scale)
        for symmetric in (False, True):
            with self.subTest(symmetric=symmetric):
                result = mod.quantize_per_group(weights, 3, bits=4, symmetric=symmetric)
                codes = result.codes.copy()
                scales = result.scales.copy()
                points = result.zero_points.copy()
                decoded = mod.dequantize_per_group(result)
                self.assertEqual(result.codes, codes)
                self.assertEqual(result.scales, scales)
                self.assertEqual(result.zero_points, points)
                self.assertIsNot(decoded, result.codes)
                decoded.clear()
                self.assertEqual(result.codes, codes)
                self.assertEqual(result.scales, scales)
                self.assertEqual(result.zero_points, points)
                again = mod.dequantize_per_group(result)
                self.assertEqual(len(again), len(weights))
                self.assertEqual(again[-1], (codes[-1] - points[-1]) * scales[-1])


if __name__ == "__main__":
    unittest.main()
