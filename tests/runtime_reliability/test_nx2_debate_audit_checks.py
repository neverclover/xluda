"""CPU-only tests for the independent Wave N2 route audit helpers."""

import copy
import math
import unittest

from tools.nx2_debate_audit_checks import (
    audit_route_set,
    estimate_public_entry_ms,
    validate_route_result,
)
from tools.nx2_debate_route_model import build_default_params, evaluate_routes


def valid_route():
    return {
        "route_id": "R-test",
        "model_kind": "estimated_route_model",
        "layer": "canonical_ai_ops",
        "metric": "example_ms",
        "baseline_ms": 3.0,
        "estimated_ms": 1.25,
        "speedup": 2.4,
        "phases_ms": {"kernel": 1.0, "dispatch": 0.25},
        "assumptions": ["CPU model only"],
    }


class TestNx2DebateAuditChecks(unittest.TestCase):
    def test_valid_route_returns_empty_errors(self):
        self.assertEqual(validate_route_result(valid_route()), [])

    def test_tampered_estimated_ms_is_reported(self):
        row = valid_route()
        row["estimated_ms"] = 1.3
        self.assertTrue(any("estimated_ms" in error for error in validate_route_result(row)))

    def test_negative_phase_is_reported(self):
        row = valid_route()
        row["phases_ms"]["dispatch"] = -0.25
        self.assertTrue(any("non-negative" in error for error in validate_route_result(row)))

    def test_nan_phase_is_reported(self):
        row = valid_route()
        row["phases_ms"]["kernel"] = math.nan
        self.assertTrue(any("finite" in error for error in validate_route_result(row)))

    def test_missing_phases_and_unknown_cost_are_reported(self):
        row = valid_route()
        del row["phases_ms"]
        row["extra_cost_ms"] = 0.4
        errors = validate_route_result(row)
        self.assertTrue(any("phases_ms" in error for error in errors))
        self.assertTrue(any("unknown positive cost" in error for error in errors))

    def test_wrong_model_kind_is_reported(self):
        row = valid_route()
        row["model_kind"] = "measured"
        self.assertTrue(any("model_kind" in error for error in validate_route_result(row)))

    def test_audit_route_set_aggregates_errors_and_count(self):
        good = valid_route()
        bad = copy.deepcopy(good)
        bad["route_id"] = "R-bad"
        bad["phases_ms"]["kernel"] = -1.0
        report = audit_route_set([good, bad])
        self.assertFalse(report["ok"])
        self.assertEqual(report["checked_count"], 2)
        self.assertNotIn("R-test", report["errors"])
        self.assertIn("R-bad", report["errors"])

    def test_public_entry_formula_replaces_prep_once(self):
        self.assertAlmostEqual(
            estimate_public_entry_ms(0.4, 0.3, 0.1, 0.05), 0.85
        )
        self.assertAlmostEqual(
            estimate_public_entry_ms(0.4, 0.3, 0.1, 0.05, fused_prep_kernel_ms=0.12, replay_overhead_ms=0.02),
            0.69,
        )

    def test_public_entry_rejects_negative_nan_and_inf(self):
        for args in (
            (-0.1, 0.1, 0.1, 0.1),
            (0.1, math.nan, 0.1, 0.1),
            (0.1, 0.1, math.inf, 0.1),
            (0.1, 0.1, 0.1, 0.1, -0.01),
            (0.1, 0.1, 0.1, 0.1, None, math.inf),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                estimate_public_entry_ms(*args)

    def test_actual_proposal_outputs_do_not_crash_audit(self):
        rows = evaluate_routes(build_default_params())
        self.assertEqual(len(rows), 3)
        for row in rows:
            errors = validate_route_result(row)
            self.assertIsInstance(errors, list)
            # The current proposal output is structurally valid.  Keep this
            # assertion explicit so a future violation is visible immediately.
            self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
