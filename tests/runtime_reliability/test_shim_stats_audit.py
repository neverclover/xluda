"""Offline tests for the snapshot auditor. Never import the GPU shim."""

import ast
import importlib.util
import json
import sys
import unittest
from collections import UserDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/shim_stats_audit.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_shim_stats_audit", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


SCHEMA = {"total": "attempts", "success": "hits", "fallback": "fallbacks", "errors": "errors"}


def counts(attempts, hits, fallbacks, errors=0):
    return {"attempts": attempts, "hits": hits, "fallbacks": fallbacks, "errors": errors}


def launches(native, python, exceptions=0):
    return {
        "launches_native_total": native,
        "launches_python_total": python,
        "internal_exceptions": exceptions,
    }


class ShimStatsAuditTests(unittest.TestCase):
    def test_default_schema_matches_shim_counters(self):
        # get_stats copies _STAT. Inspect the source without executing the shim.
        source = ROOT / "python/cuda_a770/shims/esimd_l0.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        stat = next(
            ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_STAT" for t in node.targets)
        )
        self.assertEqual(mod.DEFAULT_COUNTER_SCHEMA, {
            "total": None,
            "success": "launches_native_total",
            "fallback": "launches_python_total",
            "errors": "internal_exceptions",
        })
        enabled = {key for key in mod.DEFAULT_COUNTER_SCHEMA.values() if key}
        self.assertTrue(enabled.intersection(stat))
        self.assertLessEqual(enabled, stat.keys())
        self.assertEqual(mod.extract_counters(stat), {
            "total": None, "success": 0, "fallback": 0, "errors": 0,
        })

    def test_real_snapshots_use_launch_deltas_only(self):
        before = launches(6, 4, 2)
        after = launches(14, 6, 2)
        after.update(native_available=True, fallback_reasons={"no_spec": 42})
        result = mod.audit_esimd_claim(before, after)
        self.assertTrue(result["diff"]["complete"])
        self.assertEqual(result["deltas"], {
            "total": None, "success": 8, "fallback": 2, "errors": 0,
        })
        self.assertEqual(result["attempts_eff"], 10)
        self.assertAlmostEqual(result["hit_fraction"], 0.8)
        self.assertEqual(result["notes"], [
            "total_missing_using_success_plus_fallback_as_denominator",
        ])
        self.assertTrue(result["claim_verified"])
        self.assertEqual(result["classification"], "esimd_active_with_partial_fallback")
        self.assertEqual(result["warnings"], [])

    def test_diff_with_explicit_total(self):
        before = counts(10, 6, 4)
        after = counts(20, 14, 6)
        diff = mod.diff_snapshots(before, after, SCHEMA)
        self.assertTrue(diff["ok"])
        self.assertTrue(diff["valid"])
        self.assertTrue(diff["complete"])
        self.assertEqual(diff["deltas"], {"total": 10, "success": 8, "fallback": 2, "errors": 0})
        self.assertFalse(diff["counter_reset_or_regression_detected"])
        self.assertEqual(diff["regressed_fields"], [])
        self.assertEqual(diff["incomplete_roles"], [])
        self.assertEqual(diff["errors"], [])

    def test_regression_requires_new_baseline(self):
        before = counts(10, 6, 4)
        after = counts(20, 5, 15)
        diff = mod.diff_snapshots(before, after, SCHEMA)
        self.assertFalse(diff["ok"])
        self.assertFalse(diff["valid"])
        self.assertTrue(diff["counter_reset_or_regression_detected"])
        self.assertEqual(diff["regressed_fields"], ["success"])
        result = mod.audit_esimd_claim(before, after, schema=SCHEMA)
        self.assertFalse(result["claim_verified"])
        self.assertEqual(result["classification"], "invalid_stats_counters")
        self.assertEqual(result["diff"], diff)
        self.assertIsNone(result["hit_fraction"])
        self.assertIsNone(result["attempts_eff"])

    def test_all_fallback_cannot_verify_a_claim(self):
        result = mod.audit_esimd_claim(counts(0, 0, 0), counts(50, 0, 50), schema=SCHEMA)
        self.assertFalse(result["claim_verified"])
        self.assertEqual(result["classification"], "all_fallback_no_esimd_hits")
        self.assertEqual(result["attempts_eff"], 50)
        self.assertEqual(result["hit_fraction"], 0.0)

    def test_no_calls_including_unchanged_historical_hits(self):
        for snapshot in (counts(0, 0, 0), counts(100, 70, 30)):
            with self.subTest(snapshot=snapshot):
                result = mod.audit_esimd_claim(snapshot, snapshot, schema=SCHEMA)
                self.assertFalse(result["claim_verified"])
                self.assertEqual(result["classification"], "no_calls_observed")
                self.assertEqual(result["reason"], "zero_tracked_calls_nothing_executed_on_esimd")
                self.assertEqual(result["attempts_eff"], 0)
                self.assertIsNone(result["hit_fraction"])

    def test_partial_hits_and_policy_order(self):
        before = counts(0, 0, 0)
        after = counts(100, 70, 30)
        result = mod.audit_esimd_claim(before, after, schema=SCHEMA)
        self.assertTrue(result["claim_verified"])
        self.assertEqual(result["classification"], "esimd_active_with_partial_fallback")
        self.assertAlmostEqual(result["hit_fraction"], 0.7)
        self.assertEqual(result["notes"], [])

        for strict in (False, True):
            result = mod.audit_esimd_claim(
                before, after, schema=SCHEMA, min_hit_fraction=0.8, require_zero_fallbacks=strict,
            )
            self.assertFalse(result["claim_verified"])
            self.assertEqual(result["classification"], "hit_fraction_below_requirement")
            self.assertAlmostEqual(result["hit_fraction"], 0.7)

        result = mod.audit_esimd_claim(before, after, schema=SCHEMA, require_zero_fallbacks=True)
        self.assertFalse(result["claim_verified"])
        self.assertEqual(result["classification"], "unexpected_fallbacks_present")
        result = mod.audit_esimd_claim(before, after, schema=SCHEMA, min_hit_fraction=0.7 + 5e-13)
        self.assertTrue(result["claim_verified"])

    def test_pure_hits(self):
        result = mod.audit_esimd_claim(
            counts(0, 0, 0), counts(20, 20, 0), schema=SCHEMA,
            min_hit_fraction=1.0, require_zero_fallbacks=True,
        )
        self.assertTrue(result["claim_verified"])
        self.assertEqual(result["classification"], "esimd_active_pure")
        self.assertEqual(result["hit_fraction"], 1.0)

    def test_reported_total_includes_calls_with_unknown_outcome(self):
        result = mod.audit_esimd_claim(
            counts(0, 0, 0), counts(100, 60, 15), schema=SCHEMA, min_hit_fraction=0.7,
        )
        self.assertEqual(result["attempts_eff"], 100)
        self.assertAlmostEqual(result["hit_fraction"], 0.6)
        self.assertFalse(result["claim_verified"])
        self.assertEqual(result["classification"], "hit_fraction_below_requirement")

    def test_impossible_deltas_cannot_inflate_hit_fraction(self):
        # Each cumulative snapshot looks plausible if examined in isolation.
        before = counts(100, 20, 30)
        for after in (counts(105, 30, 30), counts(105, 25, 31), counts(100, 21, 30)):
            with self.subTest(after=after):
                result = mod.audit_esimd_claim(before, after, schema=SCHEMA)
                self.assertFalse(result["claim_verified"])
                self.assertEqual(result["classification"], "invalid_stats_counters")
                self.assertEqual(result["diff"]["errors"], ["total_below_success_plus_fallback"])
                self.assertFalse(result["diff"]["counter_reset_or_regression_detected"])
                self.assertIsNone(result["hit_fraction"])

    def test_error_increment_vetoes_success_and_always_warns(self):
        result = mod.audit_esimd_claim(counts(0, 0, 0, 3), counts(10, 10, 0, 4), schema=SCHEMA)
        self.assertEqual(result["deltas"]["errors"], 1)
        self.assertEqual(result["hit_fraction"], 1.0)
        self.assertFalse(result["claim_verified"])
        self.assertEqual(result["classification"], "esimd_errors_observed")
        self.assertEqual(result["warnings"], ["error_delta_nonzero"])

        result = mod.audit_esimd_claim(launches(0, 0), launches(0, 10, 1))
        self.assertFalse(result["claim_verified"])
        self.assertEqual(result["classification"], "all_fallback_no_esimd_hits")
        self.assertIn("error_delta_nonzero", result["warnings"])

    def test_validation_and_extraction_preserve_missing_none_and_zero(self):
        snapshot = UserDict({"hits": 0, "fallbacks": None, "errors": 2, "unrelated": False})
        report = mod.validate_snapshot(snapshot, SCHEMA)
        self.assertTrue(report["ok"])
        self.assertEqual(report["missing_keys"], ["attempts"])
        self.assertEqual(report["present_keys"], ["hits", "fallbacks", "errors"])
        self.assertEqual(report["invalid_fields"], [])
        self.assertEqual(mod.extract_counters(snapshot, SCHEMA), {
            "total": None, "success": 0, "fallback": None, "errors": 2,
        })
        disabled = {**SCHEMA, "total": None, "errors": ""}
        diff = mod.diff_snapshots({"hits": 0, "fallbacks": 0}, counts(10, 7, 3), disabled)
        self.assertTrue(diff["complete"])
        self.assertEqual(diff["incomplete_roles"], [])
        self.assertIsNone(diff["deltas"]["errors"])

    def test_invalid_before_and_after_fail_without_partial_arithmetic(self):
        good = counts(10, 5, 5)
        for value in (True, False, -1, "5", 5.0):
            with self.subTest(value=value):
                bad = counts(10, value, 5)
                report = mod.validate_snapshot(bad, SCHEMA)
                self.assertFalse(report["ok"])
                self.assertIn("hits", report["invalid_fields"][0])
                self.assertIn(type(value).__name__, report["invalid_fields"][0])
                diff = mod.diff_snapshots(bad, good, SCHEMA)
                self.assertFalse(diff["ok"])
                self.assertFalse(diff["valid"])
                self.assertFalse(diff["complete"])
                self.assertEqual(diff["errors"], ["invalid_before_snapshot"])
                self.assertEqual(diff["deltas"], dict.fromkeys(SCHEMA))
        self.assertFalse(mod.validate_snapshot(None)["ok"])
        result = mod.audit_esimd_claim(good, [], schema=SCHEMA)
        self.assertEqual(result["diff"]["errors"], ["invalid_after_snapshot"])
        self.assertFalse(result["claim_verified"])
        self.assertEqual(result["classification"], "invalid_stats_counters")
        diff = mod.diff_snapshots(42, "bad")
        self.assertEqual(diff["errors"], ["invalid_before_snapshot", "invalid_after_snapshot"])

    def test_missing_total_uses_only_observed_deltas(self):
        before = {"hits": 12, "fallbacks": 8, "errors": 0}
        after = {"hits": 15, "fallbacks": 9, "errors": 0}
        result = mod.audit_esimd_claim(before, after, schema=SCHEMA)
        self.assertTrue(result["diff"]["ok"])
        self.assertFalse(result["diff"]["complete"])
        self.assertEqual(result["diff"]["incomplete_roles"], ["total"])
        self.assertTrue(result["claim_verified"])
        self.assertEqual(result["attempts_eff"], 4)
        self.assertAlmostEqual(result["hit_fraction"], 0.75)
        self.assertEqual(result["notes"], [
            "total_missing_using_success_plus_fallback_as_denominator",
        ])

    def test_missing_hits_or_fallbacks_cannot_verify(self):
        for key, role in (("hits", "success"), ("fallbacks", "fallback")):
            for side in ("before", "after"):
                with self.subTest(role=role, side=side):
                    before = counts(0, 0, 0)
                    after = counts(10, 10, 0)
                    if side == "before":
                        del before[key]
                    else:
                        after[key] = None
                    result = mod.audit_esimd_claim(before, after, schema=SCHEMA)
                    self.assertTrue(result["diff"]["valid"])
                    self.assertFalse(result["diff"]["complete"])
                    self.assertEqual(result["diff"]["incomplete_roles"], [role])
                    self.assertIsNone(result["deltas"][role])
                    self.assertFalse(result["claim_verified"])
                    self.assertEqual(result["classification"], "insufficient_counter_data")
                    self.assertIsNone(result["hit_fraction"])

    def test_batch_preserves_order_and_bad_entries(self):
        before = launches(0, 0)
        runs = [
            {"name": "native", "before": before, "after": launches(20, 0)},
            {"name": "fallback", "before": before, "after": launches(0, 50)},
            {"name": "broken", "after": launches(1, 0)},
        ]
        summaries = mod.compare_claims_pairwise(runs)
        self.assertEqual(len(summaries), 3)
        self.assertEqual(summaries, [
            {"name": "native", "claim_verified": True,
             "classification": "esimd_active_pure", "hit_fraction": 1.0},
            {"name": "fallback", "claim_verified": False,
             "classification": "all_fallback_no_esimd_hits", "hit_fraction": 0.0},
            {"name": "broken", "claim_verified": False,
             "classification": "malformed_run_entry", "hit_fraction": None},
        ])
        more = mod.compare_claims_pairwise([
            None, {"name": "missing_after", "before": before}, runs[0],
        ])
        self.assertEqual([item["classification"] for item in more], [
            "malformed_run_entry", "malformed_run_entry", "esimd_active_pure",
        ])
        with self.assertRaisesRegex(TypeError, "list"):
            mod.compare_claims_pairwise(tuple(runs))

    def test_bad_policy_or_schema_cannot_silently_pass(self):
        before, after = launches(0, 0), launches(1, 0)
        for threshold in (-0.1, 1.1, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "min_hit_fraction"):
                mod.audit_esimd_claim(before, after, min_hit_fraction=threshold)
        with self.assertRaisesRegex(TypeError, "min_hit_fraction"):
            mod.audit_esimd_claim(before, after, min_hit_fraction=True)
        with self.assertRaisesRegex(TypeError, "require_zero_fallbacks"):
            mod.audit_esimd_claim(before, after, require_zero_fallbacks="yes")
        with self.assertRaisesRegex(ValueError, "role"):
            mod.audit_esimd_claim(before, after, schema={"sucess": "hits"})
        with self.assertRaisesRegex(TypeError, "success"):
            mod.validate_snapshot(before, {"success": 1})
        with self.assertRaisesRegex(ValueError, "distinct"):
            mod.extract_counters(after, {"success": "launches_python_total"})


class ShimStatsBoundaryTests(unittest.TestCase):
    def test_min_hit_fraction_at_tolerance_boundary(self):
        before, after = counts(10, 6, 4), counts(20, 13, 7)
        for offset, expected in ((0, True), (1e-12, True), (2e-12, False)):
            with self.subTest(offset=offset):
                result = mod.audit_esimd_claim(
                    before, after, min_hit_fraction=0.7 + offset, schema=SCHEMA,
                )
                self.assertEqual(result["hit_fraction"], 0.7)
                self.assertIs(result["claim_verified"], expected)
                self.assertEqual(
                    result["classification"],
                    "esimd_active_with_partial_fallback" if expected
                    else "hit_fraction_below_requirement",
                )

    def test_min_hit_fraction_rejects_out_of_range_and_bool(self):
        for threshold in (-1e-13, 1.0 + 1e-13, True, False):
            with self.subTest(threshold=threshold):
                with self.assertRaisesRegex(ValueError, "min_hit_fraction"):
                    mod.audit_esimd_claim(
                        launches(0, 0), launches(1, 0), min_hit_fraction=threshold,
                    )

    def test_errors_role_disabled_without_error_counters(self):
        schema = {**SCHEMA, "errors": None}
        before = {"attempts": 5, "hits": 4, "fallbacks": 1}
        after = {"attempts": 13, "hits": 12, "fallbacks": 1}
        self.assertEqual(mod.validate_snapshot(before, schema)["missing_keys"], [])
        result = mod.audit_esimd_claim(before, after, schema=schema, require_zero_fallbacks=True)
        self.assertTrue(result["diff"]["complete"])
        self.assertEqual(result["diff"]["incomplete_roles"], [])
        self.assertIsNone(result["deltas"]["errors"])
        self.assertTrue(result["claim_verified"])
        self.assertEqual(result["classification"], "esimd_active_pure")
        self.assertEqual(result["hit_fraction"], 1.0)
        self.assertEqual(result["warnings"], [])

    def test_audit_is_consistent_across_32_threads(self):
        before, after = launches(5, 3), launches(12, 6)
        ready = Barrier(32, timeout=30)

        def audit_many():
            ready.wait()
            return [
                mod.audit_esimd_claim(before, after, min_hit_fraction=threshold)
                for threshold in (0.7, 0.8) * 16
            ]

        passing = mod.audit_esimd_claim(before, after, min_hit_fraction=0.7)
        failing = mod.audit_esimd_claim(before, after, min_hit_fraction=0.8)
        self.assertTrue(passing["claim_verified"])
        self.assertFalse(failing["claim_verified"])
        with ThreadPoolExecutor(max_workers=32) as pool:
            futures = [pool.submit(audit_many) for _ in range(32)]
            for future in futures:
                self.assertEqual(future.result(), [passing, failing] * 16)
        self.assertEqual(before, launches(5, 3))
        self.assertEqual(after, launches(12, 6))

    def test_public_results_support_strict_json(self):
        before = launches(2, 1)
        invalid = launches(float("nan"), 1)
        snapshots = {
            "active": launches(9, 4),
            "idle": before,
            "reset": launches(0, 0),
            "incomplete": {},
            "error": launches(3, 1, 1),
            "invalid": invalid,
        }
        runs = []
        for name, after in snapshots.items():
            runs.append({"name": name, "before": before, "after": after})
            with self.subTest(name=name):
                report = mod.validate_snapshot(after)
                results = [
                    report, mod.diff_snapshots(before, after), mod.audit_esimd_claim(before, after),
                ]
                if report["ok"]:
                    results.append(mod.extract_counters(after))
                for result in results:
                    self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

        runs.append({"name": float("nan"), "before": before, "after": before})
        summaries = mod.compare_claims_pairwise(runs)
        self.assertIsNone(summaries[-1]["name"])
        self.assertEqual(summaries[-1]["classification"], "malformed_run_entry")
        self.assertEqual(json.loads(json.dumps(summaries, allow_nan=False)), summaries)
        with self.assertRaisesRegex(ValueError, "launches_native_total"):
            mod.extract_counters(invalid)


if __name__ == "__main__":
    unittest.main()
