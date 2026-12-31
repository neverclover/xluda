"""Offline numerical checks for the diffusion schedule reference functions."""

import importlib.util
import math
import sys
import time
import unittest
from itertools import pairwise
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/diffusion_sigmas.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_diffusion_sigmas", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class DiffusionSigmaTests(unittest.TestCase):
    def test_positive_integer_counts(self):
        self.assertEqual(mod.validate_positive_int(1), 1)
        self.assertEqual(mod.validate_positive_int(1000), 1000)
        for invalid in (True, False, 0, -1, 1.0, "2", None):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "count"):
                    mod.validate_positive_int(invalid, "count")

    def test_karras_endpoints_and_terminal_zero(self):
        sigmas = mod.karras_sigmas(10)
        self.assertEqual(len(sigmas), 11)
        self.assertAlmostEqual(sigmas[0], 14.61, delta=1e-12)
        self.assertAlmostEqual(sigmas[-2], 0.0292, delta=1e-9)
        self.assertEqual(sigmas[-1], 0.0)

        positive = mod.karras_sigmas(10, include_terminal_zero=False)
        self.assertEqual(len(positive), 10)
        self.assertEqual(positive, sigmas[:-1])
        self.assertTrue(all(s > 0.0 for s in positive))
        self.assertTrue(all(a > b for a, b in pairwise(positive)))

    def test_karras_rho_interpolation(self):
        linear = mod.karras_sigmas(3, rho=1.0)
        self.assertEqual(linear[1], (14.61 + 0.0292) / 2)
        self.assertEqual(mod.karras_sigmas(2, rho=1.0), [14.61, 0.0292, 0.0])
        # Equally spaced square roots 4, 3, 2, 1 yield non-linear sigmas.
        quadratic = mod.karras_sigmas(4, sigma_min=1.0, sigma_max=16.0, rho=2.0)
        self.assertAlmostEqual(quadratic[1], 9.0, delta=1e-12)
        self.assertAlmostEqual(quadratic[2], 4.0, delta=1e-12)

    def test_karras_extreme_rho_midpoints(self):
        # At rho=0.001 the root of 16 is 2**4000. The unit root's contribution
        # is smaller than float precision after factoring out that power.
        small = mod.karras_sigmas(3, sigma_min=1.0, sigma_max=16.0, rho=0.001)
        self.assertAlmostEqual(small[1], 16.0 * 0.5**0.001, delta=1e-12)
        # As rho grows, the midpoint tends to the geometric mean.
        large = mod.karras_sigmas(3, sigma_min=1.0, sigma_max=16.0, rho=1e18)
        self.assertAlmostEqual(large[1], 4.0, delta=1e-12)

    def test_karras_one_step_starts_at_maximum(self):
        self.assertEqual(mod.karras_sigmas(1), [14.61, 0.0])
        single = mod.karras_sigmas(1, sigma_max=5.0, include_terminal_zero=False)
        self.assertEqual(single, [5.0])
        self.assertEqual(mod.euler_steps(mod.karras_sigmas(1)), [-14.61])

    def test_karras_invalid_parameters(self):
        with self.assertRaisesRegex(ValueError, "num_steps"):
            mod.karras_sigmas(0)
        invalid_bounds = (
            (1.0, 1.0), (2.0, 1.0), (0.0, 2.0), (1.0, -1.0),
            (math.nan, 1.0), (1.0, math.inf),
        )
        for low, high in invalid_bounds:
            with self.subTest(low=low, high=high), self.assertRaises(ValueError):
                mod.karras_sigmas(3, sigma_min=low, sigma_max=high)
        for rho in (0.0, -1.0, math.nan, math.inf):
            with self.subTest(rho=rho), self.assertRaisesRegex(ValueError, "rho"):
                mod.karras_sigmas(3, rho=rho)
        with self.assertRaises(TypeError):
            mod.karras_sigmas(2, include_terminal_zero="no")

    def test_log_interpolation_geometric_midpoints(self):
        reference = [16.0, 4.0, 1.0]
        actual = mod.interpolate_log_sigmas(reference, 5)
        self.assertEqual(len(actual), 5)
        for value, expected in zip(actual, [16.0, 8.0, 4.0, 2.0, 1.0]):
            with self.subTest(expected=expected):
                self.assertTrue(math.isclose(value, expected, rel_tol=0.0, abs_tol=1e-12))
        self.assertEqual(actual[0], reference[0])
        self.assertEqual(actual[-1], reference[-1])
        self.assertEqual(mod.interpolate_log_sigmas(reference, 1), [16.0])

    def test_log_interpolation_uses_local_intervals(self):
        reference = (10.0, 8.0, 1.0, 0.1)
        # The middle position is index 1.5, between 8 and 1.
        actual = mod.interpolate_log_sigmas(reference, 3)
        self.assertEqual(actual[0], 10.0)
        self.assertAlmostEqual(actual[1], math.sqrt(8.0), delta=1e-12)
        self.assertEqual(actual[-1], 0.1)
        self.assertEqual(mod.interpolate_log_sigmas(reference, 4), list(reference))

    def test_log_interpolation_near_float_maximum(self):
        upper = sys.float_info.max
        lower = math.nextafter(upper, 0.0)
        levels = mod.interpolate_log_sigmas([upper, lower], 32)
        self.assertEqual(levels[0], upper)
        self.assertEqual(levels[-1], lower)
        self.assertTrue(all(a >= b for a, b in pairwise(levels)))

    def test_log_interpolation_rejects_invalid_grids(self):
        invalid_grids = (
            [], [1.0], [1.0, 2.0], [2.0, 2.0], [2.0, 0.0],
            [1.0, -1.0], [math.inf, 1.0], [1.0, math.nan],
        )
        for grid in invalid_grids:
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                mod.interpolate_log_sigmas(grid, 3)
        with self.assertRaises(ValueError):
            mod.interpolate_log_sigmas([2.0, 1.0], 0)
        with self.assertRaises(TypeError):
            mod.interpolate_log_sigmas([2.0, "1.0"], 3)

    def test_flow_unit_shift_is_identity(self):
        n = 10
        sigmas = mod.flow_shift_timesteps(n, shift=1.0)
        self.assertEqual(len(sigmas), n)
        for j, sigma in enumerate(sigmas):
            with self.subTest(j=j):
                self.assertAlmostEqual(sigma, (n - j) / n, delta=1e-15)
        self.assertEqual(sigmas[-1], 1 / n)
        self.assertEqual(mod.flow_shift_timesteps(1), [1.0])

    def test_flow_double_shift(self):
        n = 8
        sigmas = mod.flow_shift_timesteps(n, shift=2.0)
        self.assertEqual(len(sigmas), n)
        self.assertEqual(sigmas[0], 1.0)
        u = (n - 1) / n
        self.assertAlmostEqual(sigmas[1], 2 * u / (1 + u), delta=1e-15)
        self.assertAlmostEqual(sigmas[-1], 2 / (n + 1), delta=1e-15)
        self.assertTrue(all(a > b for a, b in pairwise(sigmas)))
        self.assertTrue(all(s > 0.0 for s in sigmas))

    def test_flow_shift_boundaries(self):
        tiny = math.ulp(0.0)
        self.assertEqual(mod.flow_shift_timesteps(2, shift=tiny), [1.0, tiny])
        with self.assertRaisesRegex(ValueError, "too small"):
            mod.flow_shift_timesteps(4, shift=tiny)
        for shift in (0.0, -2.0, math.nan, math.inf):
            with self.subTest(shift=shift), self.assertRaisesRegex(ValueError, "shift"):
                mod.flow_shift_timesteps(5, shift=shift)
        with self.assertRaises(ValueError):
            mod.flow_shift_timesteps(True)

    def test_euler_signed_differences_and_telescoping_sum(self):
        sigmas = [4.0, 2.0, 0.5, 0.0]
        dt = mod.euler_steps(sigmas)
        self.assertEqual(len(dt), len(sigmas) - 1)
        self.assertEqual(dt, [-2.0, -1.5, -0.5])
        self.assertTrue(all(step <= 0.0 for step in dt))
        self.assertEqual(sum(dt), sigmas[-1] - sigmas[0])
        self.assertEqual(sum(dt), -4.0)
        self.assertEqual(mod.euler_steps([1.0, 1.0, 0.0]), [0.0, -1.0])

    def test_euler_rejects_invalid_grids(self):
        for grid in ([], [1.0], [1.0, 2.0], [1.0, math.nan], [math.inf, 0.0]):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                mod.euler_steps(grid)

    def test_timestep_normalization_and_clipping(self):
        indices = mod.sigmas_to_timesteps([4.0, 2.0, 0.5, 0.0])
        self.assertEqual(indices, [999, 500, 125, 0])
        self.assertTrue(all(type(i) is int for i in indices))
        self.assertTrue(all(0 <= i < 1000 for i in indices))
        self.assertEqual(mod.sigmas_to_timesteps([]), [])
        self.assertEqual(mod.sigmas_to_timesteps([2.0, 1.0], 1), [0, 0])
        inferred = mod.sigmas_to_timesteps([4.0, 2.0], sigma_max_for_norm=0.0)
        self.assertEqual(inferred, [999, 500])

    def test_timestep_explicit_scale_and_rounding(self):
        # At scale 2 with 10 training steps, 0.5 and 1.5 map to 2.5 and 7.5.
        indices = mod.sigmas_to_timesteps(
            [-1.0, 0.5, 1.5, 1.99, 3.0], num_train_timesteps=10, sigma_max_for_norm=2.0
        )
        self.assertEqual(indices, [0, 2, 8, 9, 9])
        self.assertTrue(all(0 <= i < 10 for i in indices))

    def test_timestep_invalid_scale_or_count(self):
        with self.assertRaisesRegex(ValueError, "num_train_timesteps"):
            mod.sigmas_to_timesteps([], num_train_timesteps=0)
        for scale in (-1.0, math.inf, math.nan):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                mod.sigmas_to_timesteps([1.0], sigma_max_for_norm=scale)
        with self.assertRaises(ValueError):
            mod.sigmas_to_timesteps([0.0])
        with self.assertRaises(ValueError):
            mod.sigmas_to_timesteps([1.0, math.nan])


class DiffusionSigmaStressTests(unittest.TestCase):
    def test_karras_endpoints_and_monotonicity_across_rho(self):
        for rho in (0.5, 1.0, 7.0, 20.0):
            with self.subTest(rho=rho):
                grid = mod.karras_sigmas(100, sigma_min=0.01, sigma_max=80.0, rho=rho)
                self.assertEqual(len(grid), 101)
                self.assertEqual(grid[0], 80.0)
                self.assertEqual(grid[-2], 0.01)
                self.assertEqual(grid[-1], 0.0)
                self.assertTrue(all(a > b for a, b in pairwise(grid)))

    def test_log_interpolation_same_length_is_idempotent(self):
        # At index 7 of 26, (7 / 25) * 25 rounds just above the source index.
        geometric = [2.0**i for i in range(25, -1, -1)]
        irregular = mod.karras_sigmas(100, include_terminal_zero=False)
        for reference in (geometric, irregular):
            with self.subTest(length=len(reference)):
                actual = mod.interpolate_log_sigmas(reference, len(reference))
                self.assertEqual(len(actual), len(reference))
                for value, expected in zip(actual, reference):
                    self.assertAlmostEqual(value, expected, delta=1e-12)

    def test_flow_shift_1000_steps_under_50_ms(self):
        start = time.perf_counter()
        grid = mod.flow_shift_timesteps(1000, shift=3.0)
        elapsed = time.perf_counter() - start
        self.assertLess(elapsed, 0.050)
        self.assertEqual(len(grid), 1000)
        self.assertTrue(all(math.isfinite(s) and 0.0 < s <= 1.0 for s in grid))
        self.assertTrue(all(a > b for a, b in pairwise(grid)))

    def test_euler_100_step_telescoping_sum(self):
        grid = mod.karras_sigmas(100)
        steps = mod.euler_steps(grid)
        self.assertEqual(len(steps), 100)
        self.assertTrue(all(dt < 0.0 for dt in steps))
        self.assertEqual(steps[-1], -grid[-2])
        self.assertAlmostEqual(sum(steps), grid[-1] - grid[0], delta=1e-12)
        self.assertAlmostEqual(math.fsum(steps), -14.61, delta=1e-14)

    def test_boolean_numeric_arguments_are_rejected(self):
        for flag in (True, False):
            with self.subTest(flag=flag):
                with self.assertRaisesRegex(ValueError, "num_steps"):
                    mod.karras_sigmas(num_steps=flag)
                with self.assertRaisesRegex(ValueError, "num_steps"):
                    mod.interpolate_log_sigmas([2.0, 1.0], num_steps=flag)
                with self.assertRaisesRegex(ValueError, "num_steps"):
                    mod.flow_shift_timesteps(num_steps=flag)
                with self.assertRaisesRegex(ValueError, "num_train_timesteps"):
                    mod.sigmas_to_timesteps([1.0], num_train_timesteps=flag)
                for name in ("sigma_min", "sigma_max", "rho"):
                    with self.subTest(name=name), self.assertRaisesRegex(TypeError, name):
                        mod.karras_sigmas(3, **{name: flag})
                with self.assertRaisesRegex(TypeError, "shift"):
                    mod.flow_shift_timesteps(3, shift=flag)
                with self.assertRaises(TypeError):
                    mod.euler_steps([1.0, flag])
                with self.assertRaises(TypeError):
                    mod.interpolate_log_sigmas([2.0, flag], 3)
                for grid in ([1.0], []):
                    with self.subTest(grid=grid), self.assertRaisesRegex(
                        TypeError, "sigma_max_for_norm"
                    ):
                        mod.sigmas_to_timesteps(grid, sigma_max_for_norm=flag)


if __name__ == "__main__":
    unittest.main()
