"""CPU-only checks for paired benchmark statistics."""

import importlib.util
import json
import math
from pathlib import Path
import random
import unittest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "paired_bench_stats", ROOT / "tools" / "paired_bench_stats.py"
)
stats = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stats)


class QuantileTests(unittest.TestCase):
    def test_even_and_odd_linear_quantiles(self):
        for values, expected in (
            ([30, 10, 40, 20], [10, 17.5, 25, 32.5, 40]),
            ([7, 9, 1], [1, 4, 7, 8, 9]),
        ):
            original = values.copy()
            for q, answer in zip((0, 0.25, 0.5, 0.75, 1.0), expected):
                with self.subTest(n=len(values), q=q):
                    self.assertAlmostEqual(stats.quantile(values, q), answer, delta=1e-12)
                    self.assertAlmostEqual(
                        stats.quantile_sorted(sorted(values), q), answer, delta=1e-12
                    )
            self.assertEqual(values, original)

    def test_single_observation(self):
        for q in (0, 0.01, 0.5, 0.79, 1):
            for func in (stats.quantile, stats.quantile_sorted):
                value = func((-17,), q)
                self.assertIsInstance(value, float)
                self.assertEqual(value, -17.0)

    def test_invalid_quantiles(self):
        for func in (stats.quantile, stats.quantile_sorted):
            for q in (-0.1, 1.1, True, False, math.nan, math.inf, -math.inf, "0.5", None):
                with self.subTest(func=func.__name__, q=q), self.assertRaises(ValueError):
                    func([1, 2], q)

    def test_invalid_samples_rejected_before_sorting(self):
        for values in ([], (), "123", None, range(3), [1, "2"], [True], [math.nan], [math.inf]):
            with self.assertRaises(ValueError):
                stats.quantile(values, 0.5)
            with self.assertRaises(ValueError):
                stats.quantile_sorted(values, 0.5)
            with self.assertRaises(ValueError):
                stats.summary_stats(values)

    def test_validation_length_and_position(self):
        stats._validate_samples([], allow_empty=True)
        stats._validate_samples((1, 2), min_len=2)
        with self.assertRaises(ValueError):
            stats._validate_samples([1], min_len=2, allow_empty=True)
        with self.assertRaisesRegex(ValueError, r"^samples\[3\] non-finite$"):
            stats._validate_samples([0, 1, 2, -math.inf])
        with self.assertRaisesRegex(ValueError, r"^series\[1\] must be an int or float$"):
            stats._validate_samples([1, object()], name="series")


class SummaryTests(unittest.TestCase):
    def test_four_observations(self):
        result = stats.summary_stats([4, 2, 1, 3])
        expected = {
            "n": 4,
            "min": 1,
            "max": 4,
            "mean": 2.5,
            "median": 2.5,
            "p10": 1.3,
            "p25": 1.75,
            "p75": 3.25,
            "p90": 3.7,
            "p95": 3.85,
            "stdev_sample": math.sqrt(5 / 3),
        }
        self.assertEqual(result.keys(), expected.keys())
        for key, value in expected.items():
            with self.subTest(key=key):
                self.assertAlmostEqual(result[key], value, delta=1e-12)

    def test_singleton_has_no_sample_deviation(self):
        result = stats.summary_stats([8.5])
        self.assertEqual(result["n"], 1)
        self.assertIsNone(result["stdev_sample"])
        for key in ("mean", "min", "max", "median", "p10", "p25", "p75", "p90", "p95"):
            self.assertEqual(result[key], 8.5)

    def test_mean_preserves_small_residual(self):
        self.assertEqual(stats.summary_stats([1e16, 1, -1e16])["mean"], 1 / 3)

    def test_intermediate_overflow_with_finite_results(self):
        constant = stats.summary_stats([1e308, 1e308])
        self.assertEqual(constant["mean"], 1e308)
        self.assertEqual(constant["stdev_sample"], 0.0)
        spread = stats.summary_stats([-1e200, 1e200])
        self.assertAlmostEqual(spread["stdev_sample"] / 1e200, math.sqrt(2), delta=1e-12)
        with self.assertRaises(ValueError):
            stats.summary_stats([-1.5e308, 1.5e308])


class PairedComparisonTests(unittest.TestCase):
    def test_faster_candidate(self):
        result = stats.paired_comparison([100] * 10, [50] * 10)
        self.assertEqual(result["candidate_win_count"], 10)
        self.assertEqual(result["candidate_win_rate"], 1.0)
        self.assertEqual(result["mean_diff"], 50.0)
        self.assertEqual(result["median_diff"], 50.0)
        self.assertEqual(result["median_ratio"], 2.0)
        self.assertEqual(result["median_diff_ci95"], [50.0, 50.0])
        self.assertEqual(result["median_ratio_ci95"], [2.0, 2.0])
        self.assertEqual(result["bootstrap_samples"], 1000)
        self.assertEqual(result["bootstrap_ok_ratio"], 1000)
        self.assertEqual(result["bootstrap_skipped"], 0)

    def test_higher_throughput(self):
        result = stats.paired_comparison([100] * 10, [200] * 10, lower_is_better=False)
        self.assertEqual(result["candidate_win_rate"], 1.0)
        self.assertEqual(result["median_ratio"], 2.0)
        self.assertEqual(result["ratio_of_medians"], 2.0)
        self.assertEqual(result["mean_diff"], -100.0)
        self.assertEqual(result["median_diff"], -100.0)
        self.assertEqual(result["median_diff_ci95"], [-100.0, -100.0])

    def test_pair_quantiles_differ_from_ratio_of_medians(self):
        baseline, candidate = [9, 6, 3], [3, 2, 6]
        result = stats.paired_comparison(baseline, candidate, bootstrap_samples=100)
        self.assertEqual(result["median_ratio"], 3.0)
        self.assertEqual(result["ratio_of_medians"], 2.0)
        self.assertAlmostEqual(result["p10_ratio"], 1.0, delta=1e-12)
        self.assertEqual(result["p90_ratio"], 3.0)
        self.assertEqual(result["median_diff"], 4.0)
        self.assertEqual(result["mean_diff"], 7 / 3)
        self.assertEqual(baseline, [9, 6, 3])
        self.assertEqual(candidate, [3, 2, 6])

    def test_ties_remain_in_win_rate_denominator(self):
        baseline, candidate = (5, 8, 8, 4, 9), (5, 7, 9, 4, 4)
        for lower, wins, losses in ((True, 2, 1), (False, 1, 2)):
            result = stats.paired_comparison(
                baseline, candidate, lower_is_better=lower, bootstrap_samples=100
            )
            n = result["n"]
            ties = result["tie_count"]
            self.assertEqual(n, 5)
            self.assertEqual(ties, 2)
            self.assertEqual(result["candidate_win_count"], wins)
            self.assertLessEqual(wins + ties, n)
            self.assertEqual(result["candidate_win_rate"], wins / n)
            self.assertAlmostEqual(result["candidate_win_rate"] + ties / n + losses / n, 1.0)

    def test_only_zero_divisors_are_skipped_in_each_direction(self):
        baseline, candidate = [0, -8, 4, 0], [3, -4, 0, -0.0]
        for lower, expected, wins in ((True, 1.0, 1), (False, 0.25, 2)):
            result = stats.paired_comparison(
                baseline, candidate, lower_is_better=lower, bootstrap_samples=100
            )
            self.assertEqual(result["candidate_win_count"], wins)
            self.assertEqual(result["tie_count"], 1)
            self.assertEqual(result["ratio_skipped_count"], 2)
            self.assertEqual(result["median_ratio"], expected)
            summary = result["ratio_summary"]
            self.assertEqual(summary["count"], 2)
            self.assertEqual(summary["skipped_count"], 2)
            for key in ("median_ratio", "p10_ratio", "p90_ratio"):
                self.assertEqual(summary[key], result[key])

    def test_all_zero_divisors_keep_difference_interval(self):
        for lower, a, b in ((True, 7, 0), (False, 0, 7)):
            result = stats.paired_comparison(
                [a], [b], lower_is_better=lower, bootstrap_samples=100
            )
            self.assertEqual(result["ratio_summary"]["count"], 0)
            self.assertEqual(result["ratio_skipped_count"], 1)
            for key in (
                "median_ratio", "p10_ratio", "p90_ratio", "median_ratio_ci95", "ratio_of_medians"
            ):
                self.assertIsNone(result[key])
            self.assertEqual(result["bootstrap_ok_ratio"], 0)
            self.assertEqual(result["bootstrap_skipped"], 100)
            self.assertEqual(result["median_diff_ci95"], [a - b, a - b])
            self.assertEqual(result["candidate_win_rate"], 1.0)

    def test_partial_zero_divisors_in_paired_resamples(self):
        # Reference endpoints from resampling whole tuples with Random.choice
        # and statistics.quantiles(n=40, method="inclusive") on their medians.
        result = stats.paired_comparison(
            [1, 5, 8, 2, 18, 10, 20, 9],
            [0, 0, 0, 4, 2, 0, 0, 3],
            bootstrap_samples=100,
            seed=-11,
        )
        self.assertEqual(result["median_diff"], 7.0)
        self.assertEqual(result["median_ratio"], 3.0)
        self.assertIsNone(result["ratio_of_medians"])
        self.assertEqual(result["ratio_skipped_count"], 5)
        self.assertEqual(result["bootstrap_ok_ratio"], 97)
        self.assertEqual(result["bootstrap_skipped"], 3)
        self.assertEqual(result["median_ratio_ci95"], [0.5, 9.0])
        lo, hi = result["median_diff_ci95"]
        self.assertAlmostEqual(lo, 1.95, delta=1e-12)
        self.assertAlmostEqual(hi, 14.575, delta=1e-12)

    def test_reproducible_without_changing_global_rng(self):
        baseline, candidate = [11, 2, 9, 1, 4], [1, 8, 3, 0, 2]
        before = random.getstate()
        first = stats.paired_comparison(baseline, candidate, seed=42)
        second = stats.paired_comparison(baseline, candidate, seed=42)
        self.assertEqual(first, second)
        self.assertEqual(random.getstate(), before)

    def test_fixed_normal_samples(self):
        rng = random.Random(99)
        baseline = [rng.gauss(100, 5) for _ in range(500)]
        candidate = [rng.gauss(80, 5) for _ in range(500)]
        result = stats.paired_comparison(baseline, candidate, seed=12345)
        self.assertAlmostEqual(result["median_ratio"], 1.25, delta=0.05)
        lo, hi = result["median_ratio_ci95"]
        self.assertLess(lo, 1.25)
        self.assertGreater(hi, 1.25)
        self.assertLessEqual(lo, result["median_ratio"])
        self.assertLessEqual(result["median_ratio"], hi)

    def test_seed_sensitivity_follows_input_order(self):
        baseline = list(range(10, 40))
        candidate = [7, 10, 8] * 10
        results = stats.deterministic_seed_sensitivity(baseline, candidate)
        self.assertEqual(len(results), 3)
        self.assertNotEqual(results[0]["median_ratio_ci95"], results[1]["median_ratio_ci95"])
        for seed, result in enumerate(results, 1):
            expected = stats.paired_comparison(
                baseline, candidate, seed=seed, bootstrap_samples=500
            )
            self.assertEqual(result, expected)
            for key in ("median_diff_ci95", "median_ratio_ci95"):
                lo, hi = result[key]
                self.assertLessEqual(lo, hi)
        reordered = stats.deterministic_seed_sensitivity(baseline, candidate, seeds=(3, 1, 3))
        self.assertEqual(reordered, [results[2], results[0], results[2]])

    def test_invalid_pairs(self):
        for a, b in (([], []), ([], [1]), ([1], [2, 3]), (None, [2]), ([1], "2")):
            with self.assertRaises(ValueError):
                stats.paired_comparison(a, b)
        for invalid in (True, False, math.nan, math.inf, -math.inf, 1j, "1", None):
            with self.assertRaises(ValueError):
                stats.paired_comparison([1, invalid], [2, 3])
            with self.assertRaises(ValueError):
                stats.paired_comparison([2, 3], [1, invalid])

    def test_overflow_is_rejected_before_interpolation(self):
        with self.assertRaisesRegex(ValueError, r"^pair_ratios\[1\] outside float range$"):
            stats.paired_comparison([1, 1e100, 1], [0, 1e-300, 1])
        with self.assertRaisesRegex(ValueError, r"^diffs\[0\] non-finite$"):
            stats.paired_comparison([1e308], [-1e308])
        with self.assertRaises(ValueError):
            stats.quantile([10**400], 0.5)

    def test_invalid_options(self):
        for name, invalid in (
            ("bootstrap_samples", (-10, 10, 99, 100001, 1.5, 100.0, True, None)),
            ("seed", (True, False, 1.5, "1", None)),
            ("lower_is_better", (1, 0, "yes", None)),
        ):
            for value in invalid:
                with self.subTest(option=name, value=value), self.assertRaises(ValueError):
                    stats.paired_comparison([1], [2], **{name: value})


class BoundaryAndStressTests(unittest.TestCase):
    def test_large_paired_bootstrap(self):
        rng = random.Random(37)
        n = 5000
        baseline = [rng.uniform(90, 110) for _ in range(n)]
        candidate = [rng.uniform(70, 90) for _ in range(n)]
        result = stats.paired_comparison(baseline, candidate, bootstrap_samples=2000, seed=83)
        self.assertEqual(result["n"], n)
        self.assertEqual(result["ratio_summary"]["count"], n)
        self.assertEqual(result["bootstrap_samples"], 2000)
        self.assertEqual(result["bootstrap_ok_ratio"], 2000)
        self.assertEqual(result["bootstrap_skipped"], 0)
        for field in ("median_diff", "median_ratio"):
            with self.subTest(field=field):
                lo, hi = result[field + "_ci95"]
                self.assertTrue(all(math.isfinite(x) for x in (lo, result[field], hi)))
                self.assertLessEqual(lo, hi)
                self.assertLessEqual(lo, result[field])
                self.assertLessEqual(result[field], hi)

    def test_negative_and_mixed_summaries(self):
        for values, mean, median, p10, p95, variance in (
            ([-8, -2, -6, -4], -5, -5, -7.4, -2.3, 20 / 3),
            ([3, -6, 9, -2, 1], 1, 1, -4.4, 7.8, 31.5),
        ):
            with self.subTest(values=values):
                summary = stats.summary_stats(values)
                self.assertEqual(summary["min"], min(values))
                self.assertEqual(summary["max"], max(values))
                self.assertEqual(summary["mean"], mean)
                self.assertEqual(summary["median"], median)
                self.assertAlmostEqual(summary["p10"], p10, delta=1e-12)
                self.assertAlmostEqual(summary["p95"], p95, delta=1e-12)
                self.assertAlmostEqual(summary["stdev_sample"], math.sqrt(variance), delta=1e-12)

    def test_signed_ratios_keep_every_nonzero_divisor(self):
        baseline = [8, -9, 4, 8, -10]
        candidate = [-2, 3, 2, -8, -2]
        ratios = [-4, -3, 2, -1, 5]
        result = stats.paired_comparison(baseline, candidate, bootstrap_samples=200)
        self.assertEqual(result["ratio_summary"]["count"], len(ratios))
        self.assertEqual(result["ratio_skipped_count"], 0)
        self.assertEqual(result["bootstrap_ok_ratio"], 200)
        for key, q, expected in (
            ("p10_ratio", 0.1, -3.6), ("median_ratio", 0.5, -1.0), ("p90_ratio", 0.9, 3.8)
        ):
            self.assertAlmostEqual(stats.quantile(ratios, q), expected, delta=1e-12)
            self.assertAlmostEqual(result[key], expected, delta=1e-12)

    def test_custom_seeds_match_direct_comparisons(self):
        baseline, candidate = [7, 5, 12, 6, 8], [0, 2, 4, 5, 4]
        seeds = (21, 0, -9, 21, 7)
        results = stats.deterministic_seed_sensitivity(
            baseline, candidate, seeds=seeds, bootstrap_samples=137
        )
        self.assertEqual(len(results), len(seeds))
        for seed, item in zip(seeds, results, strict=True):
            with self.subTest(seed=seed):
                direct = stats.paired_comparison(
                    baseline, candidate, seed=seed, bootstrap_samples=137
                )
                self.assertEqual(item["seed"], seed)
                self.assertEqual(item["median_ratio"], direct["median_ratio"])
                self.assertEqual(item["median_ratio_ci95"], direct["median_ratio_ci95"])
                self.assertEqual(item["median_diff_ci95"], direct["median_diff_ci95"])

    def test_strict_json_round_trip(self):
        baseline, candidate = [4, -8, 0, 3], [0.0, 2, -2, 1]
        for result in (
            stats.summary_stats(baseline),
            stats.summary_stats([1]),
            stats.paired_comparison(baseline, candidate, bootstrap_samples=100),
            stats.deterministic_seed_sensitivity(baseline, candidate, bootstrap_samples=100),
        ):
            self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_strict_json_nulls_for_all_zero_divisors(self):
        zeros = [0, 0.0, -0.0]
        values = [-6, 0, 9]
        for lower, a, b in ((True, values, zeros), (False, zeros, values)):
            with self.subTest(lower=lower):
                result = stats.paired_comparison(
                    a, b, lower_is_better=lower, bootstrap_samples=100
                )
                decoded = json.loads(json.dumps(result, allow_nan=False))
                self.assertEqual(decoded, result)
                self.assertEqual(decoded["ratio_skipped_count"], 3)
                self.assertEqual(decoded["bootstrap_ok_ratio"], 0)
                self.assertEqual(decoded["bootstrap_skipped"], 100)
                for key in ("median_ratio", "p10_ratio", "p90_ratio"):
                    self.assertIsNone(decoded[key])
                    self.assertIsNone(decoded["ratio_summary"][key])
                self.assertIsNone(decoded["ratio_of_medians"])
                self.assertIsNone(decoded["median_ratio_ci95"])
                self.assertIsNotNone(decoded["median_diff_ci95"])

    def test_tiny_spread_has_nonzero_sample_deviation(self):
        result = stats.summary_stats([-1e-200, 1e-200])
        self.assertAlmostEqual(result["stdev_sample"] / 1e-200, math.sqrt(2), delta=1e-12)

    def test_sample_deviation_is_invariant_to_large_offsets(self):
        for values, gap in (([2**53, 2**53 + 1], 1), ([1e16, 1e16 + 2], 2)):
            with self.subTest(gap=gap):
                actual = stats.summary_stats(values)["stdev_sample"]
                self.assertAlmostEqual(actual, gap / math.sqrt(2), delta=1e-12)

    def test_quantiles_when_large_integers_round_to_the_same_float(self):
        base = 10**18 + 384
        values = [base + 1, base + 2]
        self.assertEqual(float(values[0]), float(values[1]))
        result = stats.summary_stats(values)
        self.assertEqual(result["min"], values[0])
        self.assertEqual(result["max"], values[1])
        for key in ("p10", "p25", "median", "p75", "p90", "p95"):
            with self.subTest(key=key):
                self.assertEqual(result[key], float(values[0]))

    def test_subnormal_medians_keep_nonzero_divisors(self):
        tiny = math.ulp(0.0)
        self.assertEqual(stats.quantile([tiny, tiny], 0.5), tiny)
        self.assertEqual(stats.quantile([tiny, 2 * tiny], 0.5), 2 * tiny)
        result = stats.paired_comparison([2 * tiny] * 2, [tiny] * 2, bootstrap_samples=100)
        self.assertEqual(result["ratio_skipped_count"], 0)
        self.assertEqual(result["ratio_of_medians"], 2.0)
        self.assertEqual(result["median_diff"], tiny)
        self.assertEqual(result["median_diff_ci95"], [tiny, tiny])


if __name__ == "__main__":
    unittest.main()
