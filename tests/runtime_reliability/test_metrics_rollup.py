"""Offline CPU tests for the standalone metrics rollup module."""

import importlib.util
import json
import math
import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "python/cuda_a770/_metrics_rollup.py"
spec = importlib.util.spec_from_file_location(
    "runtime_reliability_metrics_rollup", TARGET
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class TestLatency(unittest.TestCase):
    def test_validate_samples_ms(self):
        self.assertEqual(mod.validate_samples_ms([]), [])
        values = mod.validate_samples_ms(iter([0, 2.5, 3]))
        self.assertEqual(values, [0.0, 2.5, 3.0])
        for value in values:
            self.assertIs(type(value), float)

    def test_invalid_samples(self):
        for value in (-1.0, math.nan, math.inf, -math.inf, 10**400):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "samples"):
                    mod.validate_samples_ms([1, value])
        for value in ("1", True, False, None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "samples"):
                    mod.validate_samples_ms([value])
        for function in (mod.percentile_nearest_rank, mod.percentile_linear):
            for value in (-1.0, math.nan, math.inf):
                with self.subTest(function=function, value=value):
                    with self.assertRaises(ValueError):
                        function([0, value], 50)
        with self.assertRaises(ValueError):
            mod.latency_summary([math.nan])

    def test_nearest_rank_one_to_one_hundred(self):
        samples = [float(i) for i in range(1, 101)]
        self.assertEqual(mod.percentile_nearest_rank(samples, 50), 50.0)
        self.assertEqual(mod.percentile_nearest_rank(samples, 95), 95.0)
        self.assertEqual(mod.percentile_nearest_rank(samples, 99), 99.0)
        self.assertEqual(mod.percentile_nearest_rank(samples, 0), 1.0)
        self.assertEqual(mod.percentile_nearest_rank(samples, 100), 100.0)
        self.assertEqual(mod.percentile_nearest_rank(samples, 0.5), 1.0)
        self.assertEqual(mod.percentile_nearest_rank(samples, math.ulp(0.0)), 1.0)

    def test_linear_interpolation(self):
        samples = [10.0, 20.0, 30.0, 40.0]
        self.assertEqual(mod.percentile_linear(samples, 50), 25.0)
        self.assertEqual(mod.percentile_linear(samples, 25), 17.5)
        self.assertEqual(mod.percentile_linear(samples, 0), 10.0)
        self.assertEqual(mod.percentile_linear(samples, 100), 40.0)
        for q in (0, 50, 100):
            with self.subTest(q=q):
                self.assertEqual(mod.percentile_linear([7.0], q), 7.0)

    def test_empty_latency(self):
        self.assertIsNone(mod.percentile_nearest_rank([], 95))
        self.assertIsNone(mod.percentile_linear([], 50))
        summary = mod.latency_summary([])
        self.assertEqual(summary["count"], 0)
        self.assertIsNone(summary["min_ms"])
        self.assertIsNone(summary["max_ms"])
        self.assertIsNone(summary["mean_ms"])
        self.assertIsNone(summary["p50_ms"])
        self.assertIsNone(summary["p95_ms"])
        self.assertIsNone(summary["p99_ms"])
        self.assertIsNone(summary["p95_linear_ms"])

    def test_invalid_q_even_for_empty_or_singleton(self):
        for function in (mod.percentile_nearest_rank, mod.percentile_linear):
            for samples in ([], [7], [1, 2]):
                for q in (-0.1, 100.1, True, False, math.nan, math.inf, -math.inf):
                    with self.subTest(function=function, samples=samples, q=q):
                        with self.assertRaises(ValueError):
                            function(samples, q)
            with self.assertRaises(TypeError):
                function([1, 2], "95")

    def test_input_order_is_preserved(self):
        samples = [5, 1, 4, 1, 5]
        self.assertEqual(mod.percentile_nearest_rank(samples, 50), 4.0)
        self.assertEqual(samples, [5, 1, 4, 1, 5])
        self.assertEqual(mod.percentile_linear(samples, 25), 1.0)
        self.assertEqual(samples, [5, 1, 4, 1, 5])
        self.assertEqual(mod.latency_summary(samples)["min_ms"], 1.0)
        self.assertEqual(samples, [5, 1, 4, 1, 5])

    def test_summary_from_one_shot_iterator(self):
        summary = mod.latency_summary(iter([40, 30, 20, 10]))
        self.assertEqual(summary["count"], 4)
        self.assertEqual(summary["min_ms"], 10.0)
        self.assertEqual(summary["max_ms"], 40.0)
        self.assertEqual(summary["mean_ms"], 25.0)
        self.assertEqual(summary["p50_ms"], 20.0)
        self.assertEqual(summary["p95_ms"], 40.0)
        self.assertEqual(summary["p99_ms"], 40.0)
        self.assertAlmostEqual(summary["p95_linear_ms"], 38.5, delta=1e-12)

    def test_mean_of_large_finite_times(self):
        largest = sys.float_info.max
        summary = mod.latency_summary([largest, largest])
        self.assertEqual(summary["mean_ms"], largest)
        self.assertEqual(summary["p95_linear_ms"], largest)
        json.dumps(summary, allow_nan=False)


class TestSpeedup(unittest.TestCase):
    def test_positive_measurements(self):
        result = mod.speedup_ratio(10, 0.5)
        self.assertAlmostEqual(result["speedup"], 20.0, delta=1e-12)
        self.assertEqual(result["reason"], "ok")
        self.assertEqual(result["baseline_ms"], 10.0)
        self.assertIs(type(result["baseline_ms"]), float)
        self.assertEqual(result["candidate_ms"], 0.5)
        self.assertEqual(mod.speedup_ratio(1, 3)["speedup"], 1 / 3)

    def test_zero_measurements(self):
        candidate = mod.speedup_ratio(10, 0)
        self.assertIsNone(candidate["speedup"])
        self.assertEqual(
            candidate["reason"], "zero_candidate_time_suspicious_measurement"
        )
        self.assertEqual(candidate["candidate_ms"], 0.0)
        for value in (1, 0):
            baseline = mod.speedup_ratio(0, value)
            self.assertIsNone(baseline["speedup"])
            self.assertEqual(baseline["reason"], "zero_or_nonpositive_baseline")
            self.assertEqual(baseline["baseline_ms"], 0.0)

    def test_missing_measurement(self):
        for base, candidate in ((None, 1), (10, None), (None, None), (0, None)):
            with self.subTest(base=base, candidate=candidate):
                result = mod.speedup_ratio(base, candidate)
                self.assertIsNone(result["speedup"])
                self.assertEqual(result["reason"], "missing_measurement")
                self.assertEqual(result["baseline_ms"], base)
                self.assertEqual(result["candidate_ms"], candidate)

    def test_invalid_measurements(self):
        for value in (-1, math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "baseline_ms"):
                    mod.speedup_ratio(value, None)
                with self.assertRaisesRegex(ValueError, "candidate_ms"):
                    mod.speedup_ratio(0, value)
        with self.assertRaises(TypeError):
            mod.speedup_ratio(True, 1)
        with self.assertRaises(TypeError):
            mod.speedup_ratio(10, "1")
        with self.assertRaisesRegex(ValueError, "float range"):
            mod.speedup_ratio(10, math.ulp(0.0))


class TestRouting(unittest.TestCase):
    def test_no_launches(self):
        for counts in ({}, {"fallback": 0, "esimd": 0}):
            with self.subTest(counts=counts):
                result = mod.routing_share(counts)
                self.assertEqual(result["total"], 0)
                self.assertEqual(list(result["shares"]), sorted(counts))
                for key in counts:
                    self.assertIsNone(result["shares"][key])
                self.assertIsNone(result["esimd_share"])
                self.assertEqual(result["note"], "no_launches_recorded")

    def test_shares_with_launches(self):
        result = mod.routing_share({"esimd": 3, "fallback": 1})
        self.assertEqual(result["total"], 4)
        self.assertEqual(result["esimd_share"], 0.75)
        self.assertEqual(result["shares"]["esimd"], 0.75)
        self.assertEqual(result["shares"]["fallback"], 0.25)
        self.assertAlmostEqual(sum(result["shares"].values()), 1.0, delta=1e-12)
        self.assertEqual(result["note"], "ok")

    def test_absent_and_zero_esimd_are_distinct(self):
        absent = mod.routing_share({"other": 10})
        self.assertEqual(absent["total"], 10)
        self.assertIsNone(absent["esimd_share"])
        self.assertEqual(absent["shares"], {"other": 1.0})
        self.assertEqual(absent["note"], "esimd_key_absent")
        known = mod.routing_share({"other": 10, "esimd": 0})
        self.assertEqual(known["esimd_share"], 0.0)
        self.assertEqual(known["note"], "ok")

    def test_invalid_counters(self):
        with self.assertRaises(ValueError):
            mod.routing_share({"esimd": -1, "fallback": 1})
        for value in (True, False, 1.0, "3"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                mod.routing_share({"esimd": value})
        with self.assertRaises(TypeError):
            mod.routing_share({1: 10})
        with self.assertRaises(TypeError):
            mod.routing_share([])


class TestSnapshot(unittest.TestCase):
    def test_empty_snapshot(self):
        snapshot = mod.build_metrics_snapshot([])
        self.assertEqual(mod.METRICS_SCHEMA_VERSION, 1)
        self.assertEqual(snapshot["schema_version"], 1)
        self.assertEqual(snapshot["latency"]["count"], 0)
        self.assertIsNone(snapshot["latency"]["mean_ms"])
        self.assertIsNone(snapshot["speedup"])
        self.assertIsNone(snapshot["routing"])
        self.assertEqual(snapshot["meta"], {})
        self.assertEqual(json.loads(json.dumps(snapshot, allow_nan=False)), snapshot)

    def test_complete_snapshot(self):
        meta = {"device": "A770", "run": {"iterations": 3}}
        snapshot = mod.build_metrics_snapshot(
            [0.5, 1, 1.5],
            baseline_ms=10,
            candidate_ms=0.5,
            backend_counts={"esimd": 80, "onednn": 15, "fallback": 5},
            extra_meta=meta,
        )
        self.assertEqual(snapshot["schema_version"], 1)
        self.assertEqual(snapshot["latency"]["p50_ms"], 1.0)
        self.assertEqual(
            snapshot["speedup"],
            {"speedup": 20.0, "baseline_ms": 10.0, "candidate_ms": 0.5, "reason": "ok"},
        )
        self.assertEqual(snapshot["routing"]["total"], 100)
        self.assertEqual(snapshot["routing"]["esimd_share"], 0.8)
        self.assertEqual(snapshot["meta"], meta)
        self.assertIsNot(snapshot["meta"], meta)
        self.assertEqual(json.loads(json.dumps(snapshot, allow_nan=False)), snapshot)

    def test_partial_measurements_and_empty_counters(self):
        for times in ({"baseline_ms": 0}, {"candidate_ms": 1}):
            with self.subTest(times=times):
                snapshot = mod.build_metrics_snapshot([0], backend_counts={}, **times)
                self.assertEqual(snapshot["latency"]["mean_ms"], 0.0)
                self.assertIsNone(snapshot["speedup"]["speedup"])
                self.assertEqual(snapshot["speedup"]["reason"], "missing_measurement")
                self.assertEqual(snapshot["routing"]["note"], "no_launches_recorded")
                self.assertIsNone(snapshot["routing"]["esimd_share"])
                json.dumps(snapshot, allow_nan=False)

    def test_zero_candidate_serializes_as_null_speedup(self):
        snapshot = mod.build_metrics_snapshot([0], baseline_ms=10, candidate_ms=0)
        decoded = json.loads(json.dumps(snapshot, allow_nan=False))
        self.assertIsNone(decoded["speedup"]["speedup"])
        self.assertEqual(decoded["speedup"]["candidate_ms"], 0.0)
        self.assertEqual(
            decoded["speedup"]["reason"], "zero_candidate_time_suspicious_measurement"
        )

    def test_metadata_must_support_strict_json(self):
        for value in (object(), {1, 2}, math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "extra_meta"):
                    mod.build_metrics_snapshot([], extra_meta={"nested": [value]})
        with self.assertRaises(TypeError):
            mod.build_metrics_snapshot([], extra_meta=[])


class TestRollupBoundaries(unittest.TestCase):
    def test_percentiles_on_ten_thousand_samples(self):
        rng = random.Random(1729)
        samples = [rng.uniform(0.0, 1000.0) for _ in range(10_000)]
        summary = mod.latency_summary(samples)
        low, high = min(samples), max(samples)
        self.assertEqual(summary["count"], 10_000)
        self.assertEqual(summary["min_ms"], low)
        self.assertEqual(summary["max_ms"], high)
        p50, p95, p99 = (summary[f"p{q}_ms"] for q in (50, 95, 99))
        self.assertLessEqual(p50, p95)
        self.assertLessEqual(p95, p99)
        ordered = sorted(samples)
        for value, rank in ((p50, 5000), (p95, 9500), (p99, 9900)):
            with self.subTest(rank=rank):
                self.assertLessEqual(low, value)
                self.assertLessEqual(value, high)
                self.assertEqual(value, ordered[rank - 1])

    def test_linear_against_exact_interpolation(self):
        rng = random.Random(2718)
        samples = [rng.uniform(0.0, 50.0) for _ in range(257)]
        ordered = sorted(Fraction(x) for x in samples)
        for _ in range(20):
            q = rng.uniform(0.0, 100.0)
            with self.subTest(q=q):
                pos = Fraction(q) * (len(ordered) - 1) / 100
                lo, hi = math.floor(pos), math.ceil(pos)
                expected = ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])
                actual = mod.percentile_linear(samples, q)
                self.assertLess(abs(actual - float(expected)), 1e-12)

        # Rounding the two weighted terms can put their sum outside the interval.
        for a, b, q in (
            (0.295, 0.295, 95),
            (math.ulp(0.0), math.ulp(0.0), 50),
            (0.007, math.nextafter(0.007, math.inf), 5),
        ):
            with self.subTest(a=a, b=b, q=q):
                value = mod.percentile_linear([a, b], q)
                self.assertLessEqual(a, value)
                self.assertLessEqual(value, b)
        self.assertEqual(mod.latency_summary([0.295, 0.295])["p95_linear_ms"], 0.295)

    def test_zero_backend_counts_with_and_without_launches(self):
        counts = {"esimd": 0, "onednn": 7, "fallback": 0}
        active = mod.routing_share(counts)
        idle = mod.routing_share(dict.fromkeys(counts, 0))
        self.assertEqual(active["total"], 7)
        self.assertEqual(active["shares"]["onednn"], 1.0)
        self.assertEqual(active["esimd_share"], 0.0)
        self.assertEqual(idle["total"], 0)
        self.assertIsNone(idle["esimd_share"])
        for backend in ("esimd", "fallback"):
            with self.subTest(backend=backend):
                self.assertIs(type(active["shares"][backend]), float)
                self.assertEqual(active["shares"][backend], 0.0)
                self.assertIsNone(idle["shares"][backend])

    def test_non_serializable_metadata(self):
        circular = []
        circular.append(circular)
        for meta in ({"data": b"raw"}, {("a", "b"): 1}, {"loop": circular}):
            with self.subTest(meta=meta):
                with self.assertRaisesRegex(ValueError, "extra_meta"):
                    mod.build_metrics_snapshot([1.0], extra_meta=meta)

    def test_exact_mean_ms(self):
        self.assertEqual(mod.latency_summary([0, 0.125, 0.375, 2])["mean_ms"], 0.625)
        self.assertEqual(mod.latency_summary([7.25])["mean_ms"], 7.25)
        # The three small samples add exactly 1 ms to the mean.
        summary = mod.latency_summary([2**53, 1, 1, 2])
        self.assertEqual(summary["mean_ms"], 2**51 + 1.0)


if __name__ == "__main__":
    unittest.main()
