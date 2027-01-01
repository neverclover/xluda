"""CPU-only checks for the three-host default CC decision."""

import math
import unittest
from copy import deepcopy
from itertools import product
from random import Random

from tools.three_host_cc_flip_gate import HOST_SHAPES, WORKLOADS, evaluate_default_flip


_GREEN = {
    "cycles": {
        "rendered_count": 9, "required_count": 9, "mae_255": 0.0005,
        "max_mae_255": 0.002, "psnr_db": 60.0,
    },
    "llama": {
        "gpu_offload_layers": 24, "perplexity": 8.0, "baseline_perplexity": 8.0,
        "ttft_ms": 100.0, "baseline_ttft_ms": 100.0,
        "tok_per_s": 100.0, "baseline_tok_per_s": 100.0,
    },
    "ptx_ocloc_health": {
        "compiled_count": 12, "attempted_count": 12, "max_compile_wall_s": 4.0,
        "hang_timeout_s": 120.0, "cache_error_count": 0,
    },
}


def green_observations():
    return [
        {
            "host_shape": host, "workload": workload, "mode": mode, "thermal": thermal,
            "metrics": _GREEN[workload].copy(),
        }
        for host, workload, mode, thermal in product(
            HOST_SHAPES, WORKLOADS, ("legacy_auto", "target_sm86"), ("cold", "warm")
        )
    ]


class TestThreeHostFlipGate(unittest.TestCase):
    def setUp(self):
        self.rows = green_observations()

    def row(self, cell):
        dimensions = cell.split("/")
        return next(
            row for row in self.rows
            if [row["host_shape"], row["workload"], row["mode"], row["thermal"]] == dimensions
        )

    def metrics(self, cell):
        return self.row(cell)["metrics"]

    def assertReport(self, decision, *, missing=(), failed=(), regressed=(),
                     triggers=(), errors=()):
        report = evaluate_default_flip(self.rows)
        self.assertEqual(report, {
            "decision": decision,
            "ready": decision == "flip",
            "missing_cells": list(missing),
            "failed_threshold_cells": list(failed),
            "regressed_vs_baseline_cells": list(regressed),
            "rollback_triggers": list(triggers),
            "input_errors": list(errors),
            "evaluated_cells": 36 - len(missing),
        })
        self.assertIs(report["ready"], decision == "flip")
        self.assertIs(type(report["evaluated_cells"]), int)

    def test_complete_matrix_flips_without_mutating_input(self):
        self.assertEqual(HOST_SHAPES, ("original_exe", "renamed_exe", "python_host"))
        self.assertEqual(WORKLOADS, ("cycles", "llama", "ptx_ocloc_health"))
        self.assertEqual(len(self.rows), 36)
        before = deepcopy(self.rows)
        self.assertReport("flip")
        self.assertEqual(self.rows, before)

    def test_missing_python_host_warm(self):
        cell = "python_host/cycles/target_sm86/warm"
        self.rows.remove(self.row(cell))
        self.assertReport("hold", missing=[cell])

    def test_missing_legacy_cold(self):
        cell = "renamed_exe/llama/legacy_auto/cold"
        self.rows.remove(self.row(cell))
        self.assertReport("hold", missing=[cell])

    def test_duplicate_does_not_fill_a_gap(self):
        absent = "original_exe/llama/legacy_auto/warm"
        duplicate = "python_host/llama/legacy_auto/warm"
        self.rows.remove(self.row(absent))
        self.rows.append(deepcopy(self.row(duplicate)))
        self.assertReport("hold", missing=[absent], errors=[f"{duplicate}: duplicate observation"])

    def test_ambiguous_legacy_pair_has_no_order_dependent_comparison(self):
        cell = "renamed_exe/ptx_ocloc_health/legacy_auto/warm"
        other = deepcopy(self.row(cell))
        other["metrics"]["max_compile_wall_s"] = 1.0
        self.rows.append(other)
        self.assertReport("hold", errors=[f"{cell}: duplicate observation"])
        self.rows.reverse()
        self.assertReport("hold", errors=[f"{cell}: duplicate observation"])

    def test_python_host_mae_fails_both_checks(self):
        cell = "python_host/cycles/target_sm86/warm"
        self.metrics(cell)["mae_255"] = 0.003
        self.assertReport("hold", failed=[cell], regressed=[cell])

    def test_cycles_count_mae_and_psnr_limits(self):
        cell = "original_exe/cycles/target_sm86/cold"
        self.metrics(cell).update(mae_255=0.002, psnr_db=50.0)
        self.assertReport("flip")
        for field, value in (("rendered_count", 8), ("mae_255", 0.0021), ("psnr_db", 49.9)):
            with self.subTest(field=field):
                self.rows = green_observations()
                self.metrics(cell)[field] = value
                self.assertReport("hold", failed=[cell])

    def test_cycles_warm_delta_is_inclusive_and_host_specific(self):
        cell = "renamed_exe/cycles/target_sm86/warm"
        self.metrics("renamed_exe/cycles/legacy_auto/warm")["mae_255"] = 0.0002
        self.metrics(cell)["mae_255"] = 0.0012
        self.assertReport("flip")
        self.metrics(cell)["mae_255"] = 0.00121
        self.assertReport("hold", regressed=[cell])

    def test_llama_warm_slowdown_against_measured_legacy(self):
        cell = "python_host/llama/target_sm86/warm"
        self.metrics("python_host/llama/legacy_auto/warm")["tok_per_s"] = 98.0
        # The absolute floor is 90. The paired floor is 98 * 0.92 = 90.16.
        self.metrics(cell)["tok_per_s"] = 90.16
        self.assertReport("flip")
        self.metrics(cell)["tok_per_s"] = 90.1
        self.assertReport("hold", regressed=[cell])

    def test_llama_warm_uses_self_baseline_when_smaller(self):
        cell = "original_exe/llama/target_sm86/warm"
        self.metrics(cell).update(tok_per_s=9.2, baseline_tok_per_s=10.0)
        self.assertReport("flip")
        self.metrics(cell)["tok_per_s"] = 9.19
        self.assertReport("hold", regressed=[cell])

    def test_no_gpu_offload(self):
        cell = "renamed_exe/llama/target_sm86/cold"
        self.metrics(cell)["gpu_offload_layers"] = 0
        self.assertReport("hold", failed=[cell])

    def test_nonpositive_llama_baselines(self):
        cell = "python_host/llama/target_sm86/warm"
        for name in ("baseline_tok_per_s", "baseline_perplexity"):
            for value in (0, -1.0):
                with self.subTest(name=name, value=value):
                    self.rows = green_observations()
                    self.metrics(cell)[name] = value
                    self.assertReport("hold", failed=[cell])

    def test_llama_absolute_limits_are_inclusive_on_cold(self):
        cell = "renamed_exe/llama/target_sm86/cold"
        self.metrics(cell).update(
            baseline_perplexity=1.0, perplexity=1.01, ttft_ms=115.0, tok_per_s=90.0,
        )
        self.assertReport("flip")
        self.metrics(cell)["perplexity"] = 0.99
        self.assertReport("flip")
        for name, value in (("perplexity", 0.989), ("perplexity", 1.011),
                            ("ttft_ms", 115.01), ("tok_per_s", 89.99)):
            with self.subTest(name=name, value=value):
                self.rows = green_observations()
                self.metrics(cell).update(baseline_perplexity=1.0, perplexity=1.0)
                self.metrics(cell)[name] = value
                self.assertReport("hold", failed=[cell])

    def test_one_cache_error_blocks_flip(self):
        cell = "python_host/ptx_ocloc_health/target_sm86/warm"
        self.metrics(cell)["cache_error_count"] = 1
        self.assertReport("hold", failed=[cell])

    def test_compilation_requires_nonempty_complete_batch(self):
        cell = "original_exe/ptx_ocloc_health/target_sm86/cold"
        for compiled, attempted in ((11, 12), (0, 0)):
            with self.subTest(compiled=compiled, attempted=attempted):
                self.metrics(cell).update(compiled_count=compiled, attempted_count=attempted)
                self.assertReport("hold", failed=[cell])

    def test_warm_compile_wall_ratio(self):
        cell = "original_exe/ptx_ocloc_health/target_sm86/warm"
        self.metrics(cell)["max_compile_wall_s"] = 5.0
        self.assertReport("flip")
        self.metrics(cell)["max_compile_wall_s"] = 5.001
        self.assertReport("hold", regressed=[cell])

    def test_warm_compile_zero_baseline_requires_zero(self):
        cell = "renamed_exe/ptx_ocloc_health/target_sm86/warm"
        self.metrics("renamed_exe/ptx_ocloc_health/legacy_auto/warm")["max_compile_wall_s"] = 0
        self.metrics(cell)["max_compile_wall_s"] = 0
        self.assertReport("flip")
        self.metrics(cell)["max_compile_wall_s"] = 0.001
        self.assertReport("hold", regressed=[cell])

    def test_cold_and_legacy_are_not_warm_target_checks(self):
        self.metrics("python_host/cycles/legacy_auto/cold").update(mae_255=0.1, psnr_db=30.0)
        self.metrics("original_exe/llama/legacy_auto/warm").update(tok_per_s=60.0)
        self.metrics("renamed_exe/ptx_ocloc_health/legacy_auto/cold")["max_compile_wall_s"] = 121
        self.metrics("renamed_exe/ptx_ocloc_health/target_sm86/cold")["max_compile_wall_s"] = 119
        self.assertReport("flip")

    def test_rollback_strict_quality_and_throughput_cutoffs(self):
        cycles = "original_exe/cycles/target_sm86/cold"
        llama = "python_host/llama/target_sm86/cold"
        self.metrics(cycles).update(mae_255=0.05, psnr_db=35.0)
        self.metrics(llama)["tok_per_s"] = 75.0
        self.assertReport("hold", failed=[cycles, llama])
        self.metrics(cycles).update(mae_255=0.0501, psnr_db=34.99)
        self.metrics(llama)["tok_per_s"] = 74.99
        self.assertReport("rollback", failed=[cycles, llama], triggers=[
            f"{cycles}/mae_255", f"{cycles}/psnr_db", f"{llama}/tok_per_s",
        ])

    def test_each_severe_measurement_alone_rolls_back(self):
        for workload, name, value in (
            ("cycles", "mae_255", 0.051), ("cycles", "psnr_db", 34.0),
            ("llama", "tok_per_s", 74.0), ("ptx_ocloc_health", "max_compile_wall_s", 120.0),
        ):
            with self.subTest(name=name):
                self.rows = green_observations()
                cell = f"renamed_exe/{workload}/target_sm86/cold"
                self.metrics(cell)[name] = value
                self.assertReport("rollback", failed=[cell], triggers=[f"{cell}/{name}"])

    def test_warm_timeout_overrides_missing_coverage(self):
        cell = "python_host/ptx_ocloc_health/target_sm86/warm"
        missing = "original_exe/llama/target_sm86/cold"
        self.rows.remove(self.row(missing))
        self.metrics(cell)["max_compile_wall_s"] = 120.0
        self.assertReport("rollback", missing=[missing], failed=[cell], regressed=[cell],
                          triggers=[f"{cell}/max_compile_wall_s"])

    def test_duplicate_with_bad_sibling_metric_cannot_hide_rollback(self):
        cell = "python_host/cycles/target_sm86/warm"
        other = deepcopy(self.row(cell))
        other["metrics"].update(mae_255=0.06, psnr_db=math.nan)
        self.rows.append(other)
        for _ in range(2):
            self.assertReport("rollback", failed=[cell], triggers=[f"{cell}/mae_255"],
                              errors=[f"{cell}: duplicate observation",
                                      f"{cell}: invalid metrics.psnr_db"])
            self.rows.reverse()

    def test_all_metric_fields_reject_nonfinite_bool_and_nonnumbers(self):
        for workload, fields in _GREEN.items():
            cell = f"original_exe/{workload}/target_sm86/warm"
            for name in fields:
                for value in (True, math.nan, math.inf, -math.inf, "1", None, []):
                    with self.subTest(workload=workload, metric=name, value=value):
                        self.rows = green_observations()
                        self.metrics(cell)[name] = value
                        self.assertReport("hold", failed=[cell],
                                          errors=[f"{cell}: invalid metrics.{name}"])

    def test_count_requires_an_integer_even_when_values_compare_equal(self):
        cell = "renamed_exe/ptx_ocloc_health/target_sm86/cold"
        for value in (False, 0.0):
            with self.subTest(value=value):
                self.metrics(cell)["cache_error_count"] = value
                self.assertReport("hold", failed=[cell],
                                  errors=[f"{cell}: invalid metrics.cache_error_count"])

    def test_bad_legacy_cold_measurement_blocks_flip(self):
        cell = "python_host/llama/legacy_auto/cold"
        self.metrics(cell)["gpu_offload_layers"] = True
        self.assertReport("hold", failed=[cell],
                          errors=[f"{cell}: invalid metrics.gpu_offload_layers"])

    def test_input_cannot_raise_fixed_limits_or_reduce_required_count(self):
        for workload, name, value in (
            ("cycles", "required_count", 8), ("cycles", "max_mae_255", 0.02),
            ("ptx_ocloc_health", "hang_timeout_s", 240.0),
        ):
            with self.subTest(name=name):
                self.rows = green_observations()
                cell = f"python_host/{workload}/target_sm86/cold"
                self.metrics(cell)[name] = value
                self.assertReport("hold", failed=[cell],
                                  errors=[f"{cell}: invalid metrics.{name}"])

    def test_missing_malformed_and_empty_metrics(self):
        cell = "original_exe/cycles/target_sm86/cold"
        row = self.row(cell)
        del row["metrics"]["psnr_db"]
        self.assertReport("hold", missing=[cell], failed=[cell],
                          errors=[f"{cell}: invalid metrics.psnr_db"])
        row["metrics"] = {}
        self.assertReport("hold", missing=[cell], failed=[cell], errors=[
            f"{cell}: invalid metrics.{name}" for name in sorted(_GREEN["cycles"])
        ])
        row["metrics"] = []
        self.assertReport("hold", missing=[cell], failed=[cell],
                          errors=[f"{cell}: metrics must be a dict"])

    def test_non_dict_and_unknown_dimensions_are_safe_and_sorted(self):
        self.rows.extend([
            None, {"host_shape": [], "workload": {}, "mode": "auto", "thermal": "hot"},
        ])
        self.assertReport("hold", errors=[
            "invalid host_shape", "invalid mode", "invalid thermal", "invalid workload",
            "observation must be a dict",
        ])

    def test_empty_or_malformed_batch_cannot_flip(self):
        missing = sorted(
            "/".join((row["host_shape"], row["workload"], row["mode"], row["thermal"]))
            for row in self.rows
        )
        self.rows = []
        self.assertReport("hold", missing=missing)
        self.rows = None
        self.assertReport("hold", missing=missing, errors=["observations must be a list"])

    def test_config_requires_a_dict_and_cannot_bypass_the_policy(self):
        with self.assertRaises(TypeError):
            evaluate_default_flip(self.rows, config=[])
        self.metrics("original_exe/cycles/target_sm86/cold")["psnr_db"] = 42.0
        report = evaluate_default_flip(self.rows, config={"min_psnr_db": 40})
        self.assertEqual(report["decision"], "hold")
        self.assertEqual(report, evaluate_default_flip(self.rows))

    def test_severe_throughput_loss_overrides_missing_warm_partner(self):
        missing = "renamed_exe/llama/legacy_auto/warm"
        target = "renamed_exe/llama/target_sm86/warm"
        self.rows.remove(self.row(missing))
        self.assertReport("hold", missing=[missing])
        self.metrics(target)["tok_per_s"] = 74.99
        self.assertReport("rollback", missing=[missing], failed=[target],
                          triggers=[f"{target}/tok_per_s"])

    def test_one_malformed_extra_row_blocks_an_otherwise_complete_matrix(self):
        broken = deepcopy(self.row("original_exe/cycles/legacy_auto/cold"))
        del broken["thermal"]
        self.assertReport("flip")
        self.rows.insert(0, broken)
        self.assertReport("hold", errors=["invalid thermal"])

    def test_ttft_accepts_exact_decimal_and_float_limits_without_slack(self):
        cell = "python_host/llama/target_sm86/warm"
        metrics = self.metrics(cell)
        for baseline, decimal_limit in ((100.0, 115.0), (16.92, 19.458), (20.0, 23.0)):
            with self.subTest(baseline=baseline):
                product_limit = 1.15 * baseline
                metrics.update(baseline_ttft_ms=baseline, ttft_ms=decimal_limit)
                self.assertReport("flip")
                metrics["ttft_ms"] = product_limit
                self.assertReport("flip")
                metrics["ttft_ms"] = product_limit + 1e-9
                self.assertReport("hold", failed=[cell])
                metrics["ttft_ms"] = math.nextafter(max(decimal_limit, product_limit), math.inf)
                self.assertReport("hold", failed=[cell])

    def test_ttft_integer_limits_do_not_require_float_conversion(self):
        cell = "original_exe/llama/target_sm86/cold"
        metrics = self.metrics(cell)
        metrics.update(baseline_ttft_ms=100 * 10**400, ttft_ms=115 * 10**400)
        self.assertReport("flip")
        metrics["ttft_ms"] += 1
        self.assertReport("hold", failed=[cell])

    def test_two_shuffles_preserve_all_sorted_diagnostics(self):
        self.rows.remove(self.row("renamed_exe/cycles/legacy_auto/cold"))
        self.rows.remove(self.row("original_exe/llama/target_sm86/cold"))
        self.metrics("python_host/llama/target_sm86/warm")["tok_per_s"] = 70.0
        self.metrics("original_exe/cycles/target_sm86/warm")["mae_255"] = 0.06
        self.rows.extend([None, {"host_shape": "python_host", "workload": "cycles"}])
        expected = evaluate_default_flip(self.rows)
        self.assertEqual(expected["decision"], "rollback")
        for name in ("missing_cells", "failed_threshold_cells", "regressed_vs_baseline_cells",
                     "rollback_triggers", "input_errors"):
            self.assertGreaterEqual(len(expected[name]), 2, name)
            self.assertEqual(expected[name], sorted(expected[name]), name)
        for seed in (61, 87):
            with self.subTest(seed=seed):
                shuffled = self.rows.copy()
                Random(seed).shuffle(shuffled)
                self.assertEqual(evaluate_default_flip(shuffled), expected)

    def test_many_duplicates_cannot_hide_a_single_severe_result(self):
        cell = "python_host/cycles/target_sm86/warm"
        healthy = self.row(cell)
        severe = deepcopy(healthy)
        severe["metrics"]["psnr_db"] = 34.0
        self.rows.extend([healthy] * 500 + [severe] + [healthy] * 500)
        self.assertReport("rollback", failed=[cell], triggers=[f"{cell}/psnr_db"],
                          errors=[f"{cell}: duplicate observation"])


if __name__ == "__main__":
    unittest.main()
