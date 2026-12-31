"""CPU-only contracts for the offline ESIMD tuning runner."""

from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import importlib.util
import io
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from tools import tune_policy


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools/tune_esimd_kernels.py"
spec = importlib.util.spec_from_file_location("tune_esimd_kernels_under_test", SCRIPT)
tuner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tuner
spec.loader.exec_module(tuner)

R1 = tuner.DEFAULT_VARIANT_FAMILIES["gemv_f16"][0]
SHAPE = {"rows": 1, "n": 2048, "k": 4096}


def simulated_times(variant, shape, warmup, iters):
    rng = random.Random(43)
    base = variant.params.get("r", 1)
    return [base + rng.uniform(-0.01, 0.01) for _ in range(iters)]


def result(stem, latency, cv=0.0):
    return {"chosen_stem": stem, "measured_us": latency, "cv": cv}


def entries_for(shape, latency=2.0):
    measured = tuner.bench_variant(lambda *args: [latency] * 10, R1, shape, iters=10)
    return tuner.build_policy_entries([measured], driver_version="driver", compiler_version="cc")


class VariantTests(unittest.TestCase):
    def test_family_inventory_and_json(self):
        families = tuner.DEFAULT_VARIANT_FAMILIES
        self.assertEqual(set(families), {"gemv_f16", "gemv_bf16", "layernorm"})
        for name, dtype in (("gemv_f16", "float16"), ("gemv_bf16", "bfloat16")):
            variants = families[name]
            self.assertEqual([v.stem for v in variants], [f"{name}_r{r}" for r in range(1, 5)])
            self.assertEqual([v.params for v in variants], [{"r": r} for r in range(1, 5)])
            for variant in variants:
                self.assertEqual(variant.family, name)
                self.assertEqual(variant.supported_dtypes, (dtype,))
                data = variant.to_dict()
                self.assertEqual(json.loads(json.dumps(data)), data)
                self.assertEqual(data["supported_dtypes"], [dtype])
                self.assertIsNot(data["params"], variant.params)
        self.assertEqual(
            {v.stem for v in families["layernorm"]},
            {"layernorm_f16_w", "layernorm_f16_wb", "layernorm_bf16_wg64", "layernorm_bf16_wg128"},
        )
        self.assertEqual(tuner.CandidateVariant("v", "gemv", {}).supported_dtypes, ("float16",))

    def test_default_buckets_are_independent(self):
        for name in tuner.DEFAULT_VARIANT_FAMILIES:
            shapes = tuner.default_shape_buckets(name)
            self.assertIsInstance(shapes, list)
            self.assertTrue(shapes)
            self.assertTrue(all(isinstance(shape, dict) for shape in shapes))
            if name.startswith("gemv"):
                self.assertEqual({s["rows"] for s in shapes}, {1, 2, 3, 4})
            shapes[0].clear()
            self.assertTrue(tuner.default_shape_buckets(name)[0])
        with self.assertRaises(ValueError):
            tuner.default_shape_buckets("invalid")

    def test_median_sample_deviation_and_clock(self):
        measure = Mock(return_value=[19, 0, 8, 1, 7, 2, 6, 3, 5, 4])
        clock = Mock(return_value=2075)
        measured = tuner.bench_variant(measure, R1, SHAPE, warmup=0, iters=10, clock_reader=clock)
        measure.assert_called_once_with(R1, SHAPE, 0, 10)
        clock.assert_called_once_with()
        self.assertEqual(measured["measured_us"], 4.5)
        # Sum of squared deviations from the mean (5.5) is 262.5.
        self.assertAlmostEqual(measured["cv"], math.sqrt(262.5 / 9) / 4.5)
        self.assertEqual(measured["sample_count"], 10)
        self.assertEqual(measured["warmup"], 0)
        self.assertEqual(measured["iters"], 10)
        self.assertEqual(measured["clock_mhz"], 2075)
        self.assertEqual(measured["kernel_family"], R1.family)
        self.assertEqual(measured["shape_bucket"], SHAPE)
        self.assertEqual(measured["chosen_stem"], R1.stem)
        self.assertEqual(measured["params"], {"r": 1})

    def test_default_counts_and_constant_samples(self):
        measure = Mock(return_value=[3.75] * 50)
        measured = tuner.bench_variant(measure, R1, SHAPE)
        measure.assert_called_once_with(R1, SHAPE, 20, 50)
        self.assertEqual(measured["measured_us"], 3.75)
        self.assertEqual(measured["cv"], 0)
        self.assertIsNone(measured["clock_mhz"])

    def test_invalid_counts_and_rows_never_reach_backend(self):
        measure = Mock()
        for count in (9, -1, True, False, 10.0, "50", None):
            with self.subTest(iters=count), self.assertRaises(ValueError):
                tuner.bench_variant(measure, R1, SHAPE, iters=count)
        for warmup in (-1, True, 1.5):
            with self.subTest(warmup=warmup), self.assertRaises(ValueError):
                tuner.bench_variant(measure, R1, SHAPE, warmup=warmup)
        for rows in (0, 5, True, 1.0):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                tuner.bench_variant(measure, R1, {**SHAPE, "rows": rows})
        measure.assert_not_called()

    def test_invalid_samples_are_never_repaired(self):
        invalid = [None, [1] * 9, [1] * 11, (1,) * 10, [0] * 10]
        invalid.extend([1] * 9 + [bad] for bad in (-1, math.inf, -math.inf, math.nan, True, "1"))
        for samples in invalid:
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                tuner.bench_variant(Mock(return_value=samples), R1, SHAPE, iters=10)

    def test_fastest_and_repeatable_ties(self):
        candidates = [result("z", 2), result("b", 1), result("a", 1), result("c", 4)]
        best = tuner.select_best_variant(candidates)
        self.assertEqual(best["chosen_stem"], "a")
        self.assertEqual(best["runner_up_stem"], "b")
        self.assertEqual(best["speedup_vs_slowest_x"], 4)
        self.assertEqual(best, tuner.select_best_variant(candidates[::-1]))
        self.assertNotIn("runner_up_stem", candidates[2])
        single = tuner.select_best_variant([candidates[0]])
        self.assertIsNone(single["runner_up_stem"])
        self.assertEqual(single["speedup_vs_slowest_x"], 1)

    def test_cv_limit_is_inclusive_and_fallback_is_marked(self):
        candidates = [result("fast", 1, 0.26), result("next", 2, 0.25), result("last", 6, 0.1)]
        best = tuner.select_best_variant(candidates)
        self.assertEqual(best["chosen_stem"], "next")
        self.assertEqual(best["runner_up_stem"], "last")
        self.assertEqual(best["speedup_vs_slowest_x"], 3)
        self.assertFalse(best.get("noisy_measurement", False))
        fallback = tuner.select_best_variant(candidates, max_cv=0.05)
        self.assertIs(fallback["noisy_measurement"], True)
        self.assertEqual(fallback["chosen_stem"], "fast")
        self.assertEqual(fallback["runner_up_stem"], "next")
        self.assertEqual(fallback["speedup_vs_slowest_x"], 6)
        self.assertNotIn("noisy_measurement", candidates[0])

    def test_invalid_rankings(self):
        candidate = result("a", 1)
        for results in (
            [], [result("a", 0)], [result("a", math.nan)], [result("a", 1, -1)],
            [candidate, {**candidate, "shape_bucket": [1]}],
            [candidate, {**candidate, "kernel_family": "other"}],
        ):
            with self.subTest(results=results), self.assertRaises(ValueError):
                tuner.select_best_variant(results)
        with self.assertRaises(ValueError):
            tuner.select_best_variant([candidate], max_cv=-0.1)

    def test_policy_fields_and_axis_order(self):
        shape = {"k": 4096, "n": 2048, "rows": 1}
        measured = tuner.bench_variant(simulated_times, R1, shape, clock_reader=lambda: 2000)
        winner = tuner.select_best_variant([measured])
        entry, = tuner.build_policy_entries(
            [winner], driver_version="driver", compiler_version="cc", torch_version="version"
        )
        self.assertEqual(tune_policy.validate_entry(entry, {R1.stem}), [])
        self.assertEqual(entry["family"], R1.family)
        self.assertEqual(entry["shape"], [1, 2048, 4096])
        self.assertEqual(entry["metric_kind"], "median_us")
        self.assertEqual(entry["gpu_driver"], "driver")
        self.assertEqual(entry["compiler"], "cc")
        self.assertEqual(entry["torch_version"], "version")
        self.assertIsNotNone(datetime.fromisoformat(entry["measured_at"]).tzinfo)
        for key in ("params", "measured_us", "clock_mhz", "cv", "sample_count", "runner_up_stem"):
            self.assertEqual(entry[key], winner[key])
        with self.assertRaisesRegex(ValueError, "shape"):
            entries_for({"rows": 1, "n": -1, "k": 4096})

    def test_boundary_high_cv_excludes_both_timing_extremes(self):
        samples = ([1] * 9 + [100], [2] * 10, [6] * 10, [20] * 9 + [1000])
        candidates = [
            tuner.bench_variant(Mock(return_value=times), variant, SHAPE, iters=10)
            for variant, times in zip(tuner.DEFAULT_VARIANT_FAMILIES["gemv_f16"], samples)
        ]
        self.assertGreater(candidates[0]["cv"], 1)
        self.assertGreater(candidates[-1]["cv"], 1)
        best = tuner.select_best_variant(candidates)
        self.assertEqual(best["chosen_stem"], "gemv_f16_r2")
        self.assertEqual(best["runner_up_stem"], "gemv_f16_r3")
        self.assertEqual(best["speedup_vs_slowest_x"], 3)
        self.assertFalse(best.get("noisy_measurement", False))
        self.assertEqual(tuner.select_best_variant(candidates[::-1]), best)

    def test_boundary_ten_iterations_use_every_sample(self):
        measure = Mock(return_value=[0.0, 2.0] * 5)
        with self.assertRaisesRegex(ValueError, "iters"):
            tuner.bench_variant(measure, R1, SHAPE, iters=9)
        measure.assert_not_called()
        measured = tuner.bench_variant(measure, R1, SHAPE, iters=10)
        measure.assert_called_once_with(R1, SHAPE, 20, 10)
        self.assertEqual(measured["sample_count"], 10)
        self.assertEqual(measured["iters"], 10)
        self.assertEqual(measured["measured_us"], 1.0)
        self.assertAlmostEqual(measured["cv"], math.sqrt(10 / 9))

    def test_boundary_zero_max_cv_and_ranking_with_a_new_limit(self):
        jitter = result("fast", 1, math.nextafter(0.0, 1.0))
        stable = result("stable", 4, 0.0)
        best = tuner.select_best_variant([jitter, stable], max_cv=0)
        self.assertEqual(best["chosen_stem"], "stable")
        self.assertIsNone(best["runner_up_stem"])
        self.assertEqual(best["speedup_vs_slowest_x"], 1)
        self.assertFalse(best.get("noisy_measurement", False))

        fallback = tuner.select_best_variant([jitter, result("slow", 3, 0.1)], max_cv=0)
        self.assertIs(fallback["noisy_measurement"], True)
        self.assertEqual(fallback["chosen_stem"], "fast")
        reranked = tuner.select_best_variant([fallback, stable])
        self.assertEqual(reranked["chosen_stem"], "fast")
        self.assertEqual(reranked["runner_up_stem"], "stable")
        self.assertFalse(reranked.get("noisy_measurement", False))
        self.assertIs(fallback["noisy_measurement"], True)


class TuningFileTests(unittest.TestCase):
    def setUp(self):
        root = None
        if sys.platform == "win32":
            root = Path(r"G:\xluda-esimd\tmp\EXT01_TUNE_RUNNER")
            root.mkdir(parents=True, exist_ok=True)
        directory = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)
        self.path = self.work / "policy.json"

    def read_valid_policy(self):
        saved = json.loads(self.path.read_bytes())
        self.assertEqual(tune_policy.validate_policy(saved), [])
        self.assertEqual(saved["schema_version"], tune_policy.POLICY_SCHEMA_VERSION)
        return saved

    def test_merge_only_replaces_measured_buckets(self):
        initial = entries_for(SHAPE)
        initial[0]["extra"] = {"note": "keep", "data": [3, 4]}
        first = tuner.merge_and_save_policy(self.path, initial)
        self.assertEqual(self.read_valid_policy(), first)
        self.assertEqual(first["metadata"]["tuner"], "tools/tune_esimd_kernels.py")

        other = entries_for({**SHAPE, "rows": 2}, 4.5)
        second = tuner.merge_and_save_policy(self.path, other, tuner_name="another run")
        self.assertEqual(self.read_valid_policy(), second)
        self.assertEqual(second["metadata"]["tuner"], "another run")
        self.assertEqual(second["entries"], initial + other)

        replacement = entries_for(SHAPE, 1.75)
        final = tuner.merge_and_save_policy(self.path, replacement)
        self.assertEqual(self.read_valid_policy(), final)
        self.assertEqual(final["entries"], replacement + other)
        self.assertEqual(list(self.work.iterdir()), [self.path])

    def test_invalid_inputs_preserve_existing_file(self):
        entries = entries_for(SHAPE)
        tuner.merge_and_save_policy(self.path, entries)
        self.read_valid_policy()
        original = self.path.read_bytes()
        for batch in (entries * 2, [{**entries[0], "measured_us": 0}]):
            with self.assertRaises(ValueError):
                tuner.merge_and_save_policy(self.path, batch)
            self.assertEqual(self.path.read_bytes(), original)
        for contents in (b"null", b"{}", b"{", b'{"schema_version":1,"entries":[],"entries":[]}'):
            self.path.write_bytes(contents)
            with self.assertRaises(ValueError):
                tuner.merge_and_save_policy(self.path, entries)
            self.assertEqual(self.path.read_bytes(), contents)

    def test_readback_validation_detects_bad_disk_content(self):
        def broken_save(policy, out_path):
            out_path.write_bytes(b'{"entries":[]}')

        with patch.object(tune_policy, "save_policy", side_effect=broken_save):
            with self.assertRaisesRegex(ValueError, "schema_version"):
                tuner.merge_and_save_policy(self.path, entries_for(SHAPE))

    def test_failed_atomic_replace_preserves_prior_policy(self):
        tuner.merge_and_save_policy(self.path, entries_for(SHAPE))
        self.read_valid_policy()
        original = self.path.read_bytes()
        with patch.object(tune_policy.os, "replace", side_effect=PermissionError("in use")):
            with self.assertRaises(PermissionError):
                tuner.merge_and_save_policy(self.path, entries_for(SHAPE, 1.25))
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.work.iterdir()), [self.path])

    def test_two_tuning_runs_measure_all_candidates_and_keep_prior_dtype(self):
        measure = Mock(side_effect=simulated_times)
        clock = Mock(return_value=2010)
        previous = []
        for family in ("gemv_f16", "gemv_bf16"):
            report = tuner.run_tuning(
                [family], self.path, measure_fn=measure, clock_reader=clock,
                driver_version="driver", compiler_version="cc", warmup=3, iters=11,
            )
            shapes = tuner.default_shape_buckets(family)
            self.assertEqual(report["buckets_tuned"], len(shapes))
            self.assertEqual(report["out_path"], str(self.path))
            self.assertIs(report["policy_valid"], True)
            expected = [
                (variant, shape, 3, 11)
                for shape in shapes
                for variant in tuner.DEFAULT_VARIANT_FAMILIES[family]
            ]
            self.assertEqual([call.args for call in measure.call_args_list], expected)
            self.assertEqual(clock.call_count, len(expected))
            measure.reset_mock()
            clock.reset_mock()

            saved = self.read_valid_policy()
            self.assertEqual(len(saved["entries"]), len(previous) + len(shapes))
            for old in previous:
                self.assertIn(old, saved["entries"])
            for shape in shapes:
                dims = [shape["rows"], shape["n"], shape["k"]]
                chosen = tune_policy.select_policy_entry(saved, family, dims)
                self.assertEqual(chosen["chosen_stem"], family + "_r1")
                self.assertEqual(chosen["runner_up_stem"], family + "_r2")
                self.assertEqual(chosen["clock_mhz"], 2010)
                self.assertEqual(chosen["gpu_driver"], "driver")
                self.assertEqual(chosen["compiler"], "cc")
                self.assertEqual(chosen["sample_count"], 11)
            previous = saved["entries"]

    def test_layernorm_only_compares_equivalent_operations(self):
        def measure(variant, shape, warmup, iters):
            return [1.0 if variant.params.get("wg") == 128 else 2.0] * iters

        report = tuner.run_tuning(["layernorm"], self.path, measure_fn=measure)
        saved = self.read_valid_policy()
        shapes = tuner.default_shape_buckets("layernorm")
        self.assertEqual(report["buckets_tuned"], 3 * len(shapes))
        for shape in shapes:
            dims = [shape["rows"], shape["cols"]]
            for stem in ("layernorm_f16_w", "layernorm_f16_wb"):
                chosen = tune_policy.select_policy_entry(saved, stem, dims)
                self.assertEqual(chosen["chosen_stem"], stem)
                self.assertIsNone(chosen["runner_up_stem"])
            best = tune_policy.select_policy_entry(saved, "layernorm_bf16", dims)
            self.assertEqual(best["chosen_stem"], "layernorm_bf16_wg128")
            self.assertEqual(best["runner_up_stem"], "layernorm_bf16_wg64")
            self.assertEqual(best["speedup_vs_slowest_x"], 2)

    def test_all_noisy_winners_remain_flagged_on_disk(self):
        def noisy(variant, shape, warmup, iters):
            return [variant.params["r"]] * (iters - 1) + [1000.0]

        tuner.run_tuning(["gemv_f16"], self.path, measure_fn=noisy, iters=10)
        saved = self.read_valid_policy()
        self.assertTrue(saved["entries"])
        for entry in saved["entries"]:
            self.assertIs(entry["noisy_measurement"], True)
            self.assertGreater(entry["cv"], 0.25)
            self.assertEqual(entry["chosen_stem"], "gemv_f16_r1")
            self.assertEqual(entry["measured_us"], 1)

    def test_late_measurement_failure_keeps_prior_policy(self):
        tuner.merge_and_save_policy(self.path, entries_for(SHAPE))
        self.read_valid_policy()
        original = self.path.read_bytes()

        def incomplete(variant, shape, warmup, iters):
            return [1] * iters if shape == SHAPE else []

        with self.assertRaises(ValueError):
            tuner.run_tuning(["gemv_f16"], self.path, measure_fn=incomplete)
        self.assertEqual(self.path.read_bytes(), original)

    def test_invalid_plan_does_not_measure_or_write(self):
        measure = Mock()
        for families in ([], ["gemv_f16", "unknown"]):
            with self.assertRaises(ValueError):
                tuner.run_tuning(families, self.path, measure_fn=measure)
        measure.assert_not_called()
        self.assertFalse(self.path.exists())

    def run_cli(self, *args):
        completed = subprocess.run(
            [sys.executable, "-B", SCRIPT, *args],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return json.loads(completed.stdout)

    def test_dry_run_skips_backend_import_and_never_writes(self):
        plan = self.run_cli(
            "--dry-run", "--out", self.path, "--family", "gemv_f16",
            "--measure-fn", "missing_backend:measure",
        )
        self.assertIs(plan["dry_run"], True)
        self.assertEqual(plan["out_path"], str(self.path))
        self.assertEqual(
            [p["shape_bucket"] for p in plan["plan"]], tuner.default_shape_buckets("gemv_f16")
        )
        self.assertEqual(
            [v["stem"] for v in plan["plan"][0]["variants"]],
            [f"gemv_f16_r{r}" for r in range(1, 5)],
        )
        self.assertFalse(self.path.exists())
        self.assertIs(self.run_cli("--out", self.path)["dry_run"], True)
        self.assertEqual(list(self.work.iterdir()), [])

    def test_default_output_is_outside_repository(self):
        plan = self.run_cli()
        self.assertIs(plan["dry_run"], True)
        self.assertEqual(plan["out_path"], r"G:\xluda-esimd\tuning_policy_lab.json")
        self.assertFalse(Path(plan["out_path"]).is_relative_to(ROOT))
        stems = {v["stem"] for item in plan["plan"] for v in item["variants"]}
        self.assertEqual(len(stems), 12)

    def test_repo_write_opt_in_using_temporary_root(self):
        measure = Mock()
        with patch.object(tuner, "REPO_ROOT", self.work):
            with self.assertRaisesRegex(ValueError, "--allow-repo-write"):
                tuner.run_tuning(["gemv_f16"], self.path, measure_fn=measure)
            with self.assertRaisesRegex(ValueError, "--allow-repo-write"):
                tuner.merge_and_save_policy(self.path, entries_for(SHAPE))
            measure.assert_not_called()
            args = [
                "--family", "gemv_f16", "--out", str(self.path),
                "--measure-fn", __name__ + ":simulated_times",
            ]
            for flags in ([], ["--allow-repo"]):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as rejected:
                    tuner.main(args + flags)
                self.assertEqual(rejected.exception.code, 2)
            self.assertFalse(self.path.exists())
            output = io.StringIO()
            with redirect_stdout(output):
                status = tuner.main(args + ["--allow-repo-write"])
            self.assertEqual(status, 0)
            self.assertIs(json.loads(output.getvalue())["policy_valid"], True)
            self.assertTrue(self.read_valid_policy()["entries"])

    def test_boundary_partially_overlapping_batches_and_repeat_update(self):
        def batch(start, stop, latency):
            return [
                entries_for({**SHAPE, "n": 64 * (index + 1)}, latency)[0]
                for index in range(start, stop)
            ]

        initial = batch(0, 192, 2.0)
        initial[0]["extra"] = {"preserve": [1, 2]}
        initial[128]["extra"] = {"obsolete": True}
        tuner.merge_and_save_policy(self.path, initial)
        self.assertEqual(len(self.read_valid_policy()["entries"]), 192)

        updates = batch(128, 256, 4.0)
        tuner.merge_and_save_policy(self.path, updates[::-1])
        merged = self.read_valid_policy()
        self.assertEqual(len(merged["entries"]), 256)
        for entry in initial[:128] + updates:
            actual = tune_policy.select_policy_entry(merged, R1.family, entry["shape"])
            self.assertEqual(actual, entry)

        latest = batch(128, 129, 1.25)
        tuner.merge_and_save_policy(self.path, latest)
        saved = self.read_valid_policy()
        self.assertEqual(len(saved["entries"]), 256)
        actual = tune_policy.select_policy_entry(saved, R1.family, latest[0]["shape"])
        self.assertEqual(actual, latest[0])
        self.assertEqual(
            [entry for entry in saved["entries"] if entry["shape"] != latest[0]["shape"]],
            [entry for entry in merged["entries"] if entry["shape"] != latest[0]["shape"]],
        )

    def test_boundary_rejected_policy_preserves_original_bytes(self):
        tuner.merge_and_save_policy(self.path, entries_for(SHAPE))
        original = self.path.read_bytes()
        prior = self.read_valid_policy()
        replacement = entries_for(SHAPE, 1.0)
        other, = entries_for({**SHAPE, "rows": 2})
        for invalid in (
            {"measured_us": math.nan},
            {"params": {"r": math.inf}},
            # Distinct Python keys would produce duplicate field names in JSON.
            {"params": {1: "first", "1": "second"}},
        ):
            with self.subTest(invalid=invalid):
                with patch.object(tune_policy.os, "replace", wraps=tune_policy.os.replace) as swap:
                    with self.assertRaises(ValueError):
                        tuner.merge_and_save_policy(self.path, replacement + [{**other, **invalid}])
                    swap.assert_not_called()
                self.assertEqual(self.path.read_bytes(), original)
                self.assertEqual(self.read_valid_policy(), prior)
                self.assertEqual(list(self.work.iterdir()), [self.path])


if __name__ == "__main__":
    unittest.main()
