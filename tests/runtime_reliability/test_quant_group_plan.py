"""Offline CPU checks for the group-wise integer quantization reference."""

import importlib.util
import math
import random
import sys
import unittest
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/quant_group_plan.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_quant_group_plan", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class RoundingAndFormatTests(unittest.TestCase):
    def test_rounding_golden_vectors(self):
        ties = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
        self.assertEqual([mod.round_half_even(x) for x in ties], [-2, -2, 0, 0, 2, 2])
        self.assertEqual([mod.round_half_away(x) for x in ties], [-3, -2, -1, 1, 2, 3])
        for rnd in (mod.round_half_even, mod.round_half_away):
            with self.subTest(rounding=rnd.__name__):
                self.assertEqual(rnd(1.4), 1)
                self.assertEqual(rnd(1.6), 2)
                self.assertEqual(rnd(-1.6), -2)
                self.assertIs(type(rnd(0.5)), int)
                self.assertEqual(rnd(-3), -3)

    def test_rounding_float_boundaries(self):
        below = math.nextafter(0.5, 0.0)
        above = math.nextafter(0.5, 1.0)
        for rnd in (mod.round_half_even, mod.round_half_away):
            self.assertEqual(rnd(below), 0)
            self.assertEqual(rnd(-below), 0)
            self.assertEqual(rnd(above), 1)
            self.assertEqual(rnd(-above), -1)
            self.assertEqual(rnd(float(2**52 + 1)), 2**52 + 1)

    def test_rounding_invalid_values(self):
        for rnd in (mod.round_half_even, mod.round_half_away):
            for bad in (math.nan, math.inf, -math.inf):
                with self.subTest(rounding=rnd.__name__, value=bad):
                    with self.assertRaises(ValueError):
                        rnd(bad)
            for bad in (True, "x"):
                with self.assertRaises(TypeError):
                    rnd(bad)

    def test_code_ranges(self):
        self.assertEqual(mod.qmin_qmax(8, True), (-127, 127))
        self.assertEqual(mod.qmin_qmax(4, True), (-7, 7))
        self.assertEqual(mod.qmin_qmax(4, False, unsigned=True), (0, 15))
        self.assertEqual(mod.qmin_qmax(8, False), (-128, 127))
        self.assertEqual(mod.qmin_qmax(4, False), (-8, 7))
        self.assertEqual(mod.qmin_qmax(8, False, unsigned=True), (0, 255))

    def test_invalid_format(self):
        for bits in (16, True, 4.0, "8"):
            with self.assertRaises(ValueError):
                mod.qmin_qmax(bits, True)
        with self.assertRaises(TypeError):
            mod.qmin_qmax(4, 1)
        with self.assertRaises(TypeError):
            mod.qmin_qmax(4, False, unsigned=0)
        with self.assertRaises(ValueError):
            mod.quantize_group([1.0], 1.0, 0, 4, True, unsigned=True)
        with self.assertRaises(ValueError):
            mod.compute_scale_zero_point([0.0], dict(bits=4, symmetric=True, unsigned=True))
        with self.assertRaises(ValueError):
            mod.compute_scale_zero_point([0.0], dict(bits=4, symmetric=True, rounding="up"))
        with self.assertRaises(ValueError):
            mod.quantize_group([1.0], 1.0, 0, 4, True, rounding="down")


class GroupTests(unittest.TestCase):
    def test_symmetric_int8_hand_calculation(self):
        values = [-2.0, -1.0, 0.0, 1.0, 2.0]
        params = dict(bits=8, symmetric=True)
        scale, zp = mod.compute_scale_zero_point(values, params)
        self.assertAlmostEqual(scale, 2.0 / 127.0, delta=1e-15)
        self.assertEqual(zp, 0)
        self.assertEqual(1.0 / scale, 63.5)
        codes = mod.quantize_group(values, scale, zp, **params)
        self.assertEqual(codes, [-127, -64, 0, 64, 127])
        self.assertTrue(all(type(q) is int for q in codes))
        restored = mod.dequantize_group(codes, scale, zp)
        for actual, expected in zip(restored, values, strict=True):
            self.assertIs(type(actual), float)
            self.assertLessEqual(abs(actual - expected), 0.5 * scale + 1e-12)

    def test_rounding_before_zero_point_addition(self):
        values = [-63.5, -62.5, 62.5, 63.5]
        self.assertEqual(
            mod.quantize_group(values, 1.0, 0, 8, True), [-64, -62, 62, 64]
        )
        self.assertEqual(
            mod.quantize_group(values, 1.0, 0, 8, True, rounding="half_away"),
            [-64, -63, 63, 64],
        )
        # Adding an odd zero point before half-even rounding would change both ties.
        self.assertEqual(mod.quantize_group([-0.5, 0.5], 1.0, 3, 4, False), [3, 3])

    def test_affine_zero_point_ties(self):
        # Both intervals have scale 1. The unrounded zero points are 2.5 and -0.5.
        unsigned = dict(bits=4, symmetric=False, unsigned=True)
        signed = dict(bits=4, symmetric=False)
        for rounding, pos, neg in (("half_even", 2, 0), ("half_away", 3, -1)):
            with self.subTest(rounding=rounding):
                self.assertEqual(
                    mod.compute_scale_zero_point([-2.5, 12.5], dict(unsigned, rounding=rounding)),
                    (1.0, pos),
                )
                self.assertEqual(
                    mod.compute_scale_zero_point([-7.5, 7.5], dict(signed, rounding=rounding)),
                    (1.0, neg),
                )

    def test_zero_group_fallback(self):
        values = [0.0, 0.0]
        cases = ((True, False, 0), (False, False, -8), (False, True, 0))
        for symmetric, unsigned, expected_zp in cases:
            params = dict(bits=4, symmetric=symmetric, unsigned=unsigned)
            with self.subTest(**params):
                scale, zp = mod.compute_scale_zero_point(values, params)
                self.assertEqual(scale, 1.0)
                self.assertTrue(math.isfinite(scale))
                self.assertIs(type(zp), int)
                self.assertEqual(zp, expected_zp)
                codes = mod.quantize_group(values, scale, zp, **params)
                self.assertEqual(codes, [zp, zp])
                self.assertEqual(mod.dequantize_group(codes, scale, zp), [0.0, 0.0])

    def test_affine_nonzero_constants_include_zero(self):
        params = dict(bits=4, symmetric=False, unsigned=True)
        for c, expected_zp, expected_code in ((3.5, 0, 15), (-3.5, 15, 0)):
            values = [c, c, c]
            scale, zp = mod.compute_scale_zero_point(values, params)
            self.assertEqual(scale, 3.5 / 15)
            self.assertEqual(zp, expected_zp)
            codes = mod.quantize_group(values, scale, zp, **params)
            self.assertEqual(codes, [expected_code] * 3)
            for actual in mod.dequantize_group(codes, scale, zp):
                self.assertLessEqual(abs(actual - c), 0.5 * scale + 1e-9)

    def test_saturate_without_wrapping(self):
        values = [-100.0, 100.0]
        self.assertEqual(mod.quantize_group(values, 1.0, 0, 4, True), [-7, 7])
        self.assertEqual(mod.quantize_group(values, 1.0, 5, 4, False, True), [0, 15])
        self.assertEqual(mod.quantize_group(values, 1e-310, 0, 4, False), [-8, 7])
        for zp in (16, -1, True, 1.0):
            with self.assertRaises(ValueError):
                mod.quantize_group(values, 1.0, zp, 4, False, unsigned=True)

    def test_invalid_group_elements(self):
        params = dict(bits=8, symmetric=True)
        with self.assertRaises(ValueError):
            mod.compute_scale_zero_point([], params)
        cases = (
            (True, TypeError), ("1", TypeError), (math.nan, ValueError),
            (math.inf, ValueError), (-math.inf, ValueError),
        )
        for bad, error in cases:
            with self.subTest(value=bad):
                with self.assertRaises(error):
                    mod.compute_scale_zero_point([0.0, bad, 1.0], params)
                with self.assertRaises(error):
                    mod.quantize_group([bad], 1.0, 0, **params)
        for bad in (True, 1.0, "2"):
            with self.assertRaises(TypeError):
                mod.dequantize_group([bad], 1.0, 0)
        with self.assertRaises(TypeError):
            mod.dequantize_group([1], 1.0, False)

    def test_invalid_scales(self):
        for scale in (0.0, -1.0, math.nan, math.inf, -math.inf):
            with self.subTest(scale=scale):
                with self.assertRaises(ValueError):
                    mod.quantize_group([1.0], scale, 0, 8, True)
                with self.assertRaises(ValueError):
                    mod.dequantize_group([1], scale, 0)
        with self.assertRaises(TypeError):
            mod.quantize_group([1.0], True, 0, 8, True)
        with self.assertRaises(TypeError):
            mod.dequantize_group([1], "1", 0)

    def test_float_range_limits(self):
        # The full span overflows a float, but the per-step scale still fits.
        params = dict(bits=4, symmetric=False, unsigned=True)
        scale, zp = mod.compute_scale_zero_point([-1e308, 1e308], params)
        self.assertEqual(scale, (1e308 / 15) * 2)
        self.assertEqual(zp, 8)
        self.assertEqual(mod.quantize_group([0.0], scale, zp, **params), [zp])
        with self.assertRaisesRegex(ValueError, "scale"):
            mod.compute_scale_zero_point([math.ulp(0.0)], params)
        with self.assertRaisesRegex(ValueError, "finite"):
            mod.dequantize_group([2], sys.float_info.max, 0)


class GroupedTensorTests(unittest.TestCase):
    def test_short_tail_is_calibrated_independently(self):
        rows = [[0.0] * 8 + [10.0, -10.0], [7.0] * 4 + [-14.0] * 4 + [0.0, 0.0]]
        packed = mod.quantize_grouped_tensor(rows, group_size=4, bits=4)
        self.assertEqual(packed["num_rows"], 2)
        self.assertEqual(packed["cols"], 10)
        self.assertEqual(packed["group_size"], 4)
        self.assertEqual(packed["bits"], 4)
        self.assertIs(packed["symmetric"], True)
        self.assertIs(packed["unsigned"], False)
        self.assertEqual(packed["rounding"], "half_even")
        self.assertEqual([len(row) for row in packed["scales"]], [3, 3])
        self.assertEqual(packed["scales"][0], [1.0, 1.0, 10.0 / 7.0])
        self.assertEqual(packed["scales"][1], [1.0, 2.0, 1.0])
        self.assertEqual(packed["zero_points"], [[0, 0, 0], [0, 0, 0]])
        self.assertEqual(packed["q"][0], [0] * 8 + [7, -7])
        self.assertEqual(packed["q"][1], [7] * 4 + [-7] * 4 + [0, 0])
        restored = mod.dequantize_grouped_tensor(packed)
        self.assertEqual([len(row) for row in restored], [10, 10])
        self.assertEqual(restored, rows)

    def test_complete_groups_and_larger_than_row(self):
        rows = [[-2.5, 0.0, 12.5, 0.0, 1.0, 15.0]]
        packed = mod.quantize_grouped_tensor(
            rows, 3, bits=4, symmetric=False, unsigned=True, rounding="half_away"
        )
        self.assertEqual(packed["scales"], [[1.0, 1.0]])
        self.assertEqual(packed["zero_points"], [[3, 0]])
        self.assertEqual(packed["q"], [[0, 3, 15, 0, 1, 15]])
        self.assertEqual(
            mod.dequantize_grouped_tensor(packed), [[-3.0, 0.0, 12.0, 0.0, 1.0, 15.0]]
        )
        single = mod.quantize_grouped_tensor([[127.0, 0.0]], group_size=8)
        self.assertEqual(single["scales"], [[1.0]])
        self.assertEqual(single["q"], [[127, 0]])

    def test_half_step_error_bound_across_formats(self):
        rows = [
            [-5.25, 0.0, 1.5, 9.75, 2.0, 3.25, 6.5, 8.0, -0.125],
            [-8.0, -4.25, -2.5, -1.0, 0.0, 0.0, 0.0, 0.0, 12.0],
        ]
        for bits in (4, 8):
            for symmetric, unsigned in ((True, False), (False, False), (False, True)):
                for rounding in ("half_even", "half_away"):
                    with self.subTest(
                        bits=bits, symmetric=symmetric, unsigned=unsigned, rounding=rounding
                    ):
                        packed = mod.quantize_grouped_tensor(
                            rows, 4, bits, symmetric, unsigned, rounding
                        )
                        restored = mod.dequantize_grouped_tensor(packed)
                        for i, row in enumerate(rows):
                            for j, value in enumerate(row):
                                scale = packed["scales"][i][j // 4]
                                error = abs(restored[i][j] - value)
                                self.assertLessEqual(error, 0.5 * scale + 1e-12)

    def test_invalid_input_shape_and_group_size(self):
        for rows in ([], [[]], [[1.0], [2.0, 3.0]], [[1.0], []]):
            with self.assertRaises(ValueError):
                mod.quantize_grouped_tensor(rows, 4)
        for size in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                mod.quantize_grouped_tensor([[1.0]], size)

    def test_packed_shape_validation(self):
        packed = mod.quantize_grouped_tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], 2)
        for field in ("scales", "zero_points", "q"):
            with self.subTest(field=field):
                short = deepcopy(packed)
                short[field].pop()
                with self.assertRaisesRegex(ValueError, field):
                    mod.dequantize_grouped_tensor(short)
                narrow = deepcopy(packed)
                narrow[field][1].pop()
                with self.assertRaisesRegex(ValueError, field):
                    mod.dequantize_grouped_tensor(narrow)
                wide = deepcopy(packed)
                wide[field][0].append(1)
                with self.assertRaisesRegex(ValueError, field):
                    mod.dequantize_grouped_tensor(wide)
        for field in ("cols", "num_rows", "group_size"):
            with self.assertRaisesRegex(ValueError, field):
                mod.dequantize_grouped_tensor({**packed, field: 0})
        del packed["zero_points"]
        with self.assertRaisesRegex(ValueError, "zero_points"):
            mod.dequantize_grouped_tensor(packed)

    def test_packed_value_validation(self):
        packed = mod.quantize_grouped_tensor([[1.0]], 1, bits=4)
        for field, bad in (("scales", math.nan), ("zero_points", 8), ("q", -8)):
            with self.assertRaises(ValueError):
                mod.dequantize_grouped_tensor({**packed, field: [[bad]]})
        for bad_code in (True, 8.0, None):
            with self.assertRaisesRegex(TypeError, "integer"):
                mod.dequantize_grouped_tensor({**packed, "q": [[bad_code]]})


class GroupedBoundaryTests(unittest.TestCase):
    def test_seeded_group_error_bound(self):
        rng = random.Random(6174)
        # Distinct widths guarantee 100 distinct format and shape combinations.
        for case, cols in enumerate(rng.sample(range(1, 130), k=100)):
            group_size = rng.randint(1, 64)
            bits = rng.choice((4, 8))
            symmetric, unsigned = rng.choice(((True, False), (False, False), (False, True)))
            rows = [
                [rng.uniform(lo, hi) for _ in range(cols)]
                for lo, hi in ((-32.0, 32.0), (0.0, 0.25), (-1000.0, 0.0))
            ]
            for rounding in ("half_even", "half_away"):
                with self.subTest(
                    case=case, cols=cols, group_size=group_size, bits=bits,
                    symmetric=symmetric, unsigned=unsigned, rounding=rounding,
                ):
                    packed = mod.quantize_grouped_tensor(
                        rows, group_size, bits, symmetric, unsigned, rounding
                    )
                    restored = mod.dequantize_grouped_tensor(packed)
                    self.assertEqual([len(row) for row in restored], [cols] * len(rows))
                    for i, row in enumerate(rows):
                        for j, x in enumerate(row):
                            scale = packed["scales"][i][j // group_size]
                            self.assertLessEqual(
                                abs(restored[i][j] - x), 0.5 * scale + 1e-9,
                                msg=f"row {i}, column {j}, scale {scale}",
                            )

    def test_rounding_modes_differ_in_full_and_tail_groups(self):
        rows = [[-7.0, -2.5, 0.5, 7.0, 14.0, 5.0, -1.0]]
        even = mod.quantize_grouped_tensor(rows, 4, bits=4, rounding="half_even")
        away = mod.quantize_grouped_tensor(rows, 4, bits=4, rounding="half_away")
        self.assertEqual(even["scales"], [[1.0, 2.0]])
        self.assertEqual(away["scales"], even["scales"])
        self.assertNotEqual(even["q"], away["q"])
        self.assertEqual(even["q"], [[-7, -2, 0, 7, 7, 2, 0]])
        self.assertEqual(away["q"], [[-7, -3, 1, 7, 7, 3, -1]])

    def test_input_rows_unchanged(self):
        rows = [[-3.25, 1.5, 5.75], [8.0, 0.0, -2.5]]
        original = deepcopy(rows)
        row_refs = rows.copy()
        packed = mod.quantize_grouped_tensor(rows, 2, bits=4, symmetric=False, unsigned=True)
        self.assertEqual(rows, original)
        restored = mod.dequantize_grouped_tensor(packed)
        for i, ref in enumerate(row_refs):
            self.assertIs(rows[i], ref)
            self.assertIsNot(packed["q"][i], ref)
            self.assertIsNot(restored[i], ref)
        packed["q"][0][0] = 13
        restored[1][0] = -7.0
        self.assertEqual(rows, original)

    def test_packed_dimensions_disagree_with_data(self):
        rows = [[1.0, 2.0, 3.0, 4.0, 5.0], [0.0] * 5]
        packed = mod.quantize_grouped_tensor(rows, group_size=2)
        # Six columns would still need three groups, but the code rows are too short.
        for field, bad_size in (("num_rows", 3), ("cols", 6), ("group_size", 3)):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    mod.dequantize_grouped_tensor({**packed, field: bad_size})
        missing_tail = deepcopy(packed)
        missing_tail["scales"][1].pop()
        missing_tail["zero_points"][1].pop()
        with self.assertRaises(ValueError):
            mod.dequantize_grouped_tensor(missing_tail)

    def test_nonpositive_scale_including_last_group(self):
        packed = mod.quantize_grouped_tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], 2)
        for scale in (0.0, -0.0, -math.ulp(0.0), -1.0):
            with self.subTest(scale=scale):
                with self.assertRaises(ValueError):
                    mod.quantize_group([0.0], scale, 0, 8, True)
                with self.assertRaises(ValueError):
                    mod.dequantize_group([0], scale, 0)
                packed["scales"][1][-1] = scale
                with self.assertRaisesRegex(ValueError, "scale"):
                    mod.dequantize_grouped_tensor(packed)


if __name__ == "__main__":
    unittest.main()
