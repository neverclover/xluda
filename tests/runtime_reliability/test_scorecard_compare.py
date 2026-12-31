"""Offline release scorecard tests. The optional real card is read-only."""

import importlib.util
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest
from copy import deepcopy


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/scorecard_compare.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_scorecard_compare", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class ScorecardCompareTests(unittest.TestCase):
    def test_00_real_compat_card_is_read_only(self):
        path = Path(r"G:\cuda-a770-testbed\results\compat_scorecard.json")
        if not path.exists():
            self.skipTest(f"Optional testbed scorecard is absent: {path}")
        before = path.stat()
        result = mod.load_scorecard(path)
        self.assertIs(result["ok"], True)
        self.assertTrue(mod.normalize_checks(result["data"]))
        after = path.stat()
        self.assertEqual(before.st_size, after.st_size)
        self.assertEqual(before.st_mtime_ns, after.st_mtime_ns)

    def test_load_success_and_errors(self):
        temp_root = r"G:\xluda-esimd\tmp\RC10_SCORECARD_COMPARE"
        os.makedirs(temp_root, exist_ok=True)
        d = tempfile.mkdtemp(dir=temp_root)
        self.addCleanup(shutil.rmtree, d, True)
        path = Path(d) / "card.json"
        self.assertEqual(mod.load_scorecard(path), {
            "ok": False, "error": "file_not_found", "path": str(path),
        })
        for content in (b'{"score":', b'[{"status":"PASS"}]', b'\xff', b'{"score":NaN}'):
            with self.subTest(content=content):
                path.write_bytes(content)
                self.assertEqual(mod.load_scorecard(str(path)), {
                    "ok": False, "error": "invalid_json_or_not_dict",
                })
        path.write_text('{"score": 140}', encoding="utf-8-sig")
        self.assertEqual(mod.load_scorecard(str(path)), {
            "ok": True, "path": str(path), "data": {"score": 140},
        })
        for invalid in (None, 3, [], b"card.json"):
            with self.subTest(path=invalid), self.assertRaisesRegex(TypeError, "path"):
                mod.load_scorecard(invalid)

    def test_status_and_boolean_agreement(self):
        statuses = ["PASS", "pass", "PASS_WITH_WARNINGS", "[FAIL]", "FAIL",
                    "SKIP", "BOUNDARY", "[PASS]", " PASS "]
        rows = [{"name": s, "status": s, "score": 1} for s in statuses]
        rows.extend([
            {"id": "conflict", "passed": True, "status": "FAIL"},
            {"check": "veto", "ok": False, "status": "pass"},
            {"name": "disagree", "ok": True, "passed": False},
            {"name": "agree", "passed": True, "status": "Pass", "score": 0},
        ])
        checks = mod.normalize_checks({"checks": rows})
        self.assertEqual(len(checks), 13)
        for name in statuses:
            with self.subTest(status=name):
                self.assertIs(checks[name]["passed"], name in ("PASS", "pass"))
                self.assertEqual(checks[name]["status"], name)
        self.assertFalse(checks["conflict"]["passed"])
        self.assertFalse(checks["veto"]["passed"])
        self.assertFalse(checks["disagree"]["passed"])
        self.assertTrue(checks["agree"]["passed"])

    def test_mapping_and_list_sources(self):
        data = {"checks": [], "results": {
            "boolean": False,
            "numeric": 2.5,
            "zero": 0,
            "credit": {"score": 1, "max_score": 2},
            "explicit": {"ok": True, "score": 1, "max_score": 2},
        }}
        results = mod.normalize_checks(data)
        self.assertEqual(results["boolean"], {
            "passed": False, "status": "FAIL", "score": None, "max_score": None,
        })
        self.assertEqual(results["numeric"]["score"], 2.5)
        self.assertTrue(results["numeric"]["passed"])
        self.assertFalse(results["zero"]["passed"])
        self.assertFalse(results["credit"]["passed"])
        self.assertTrue(results["explicit"]["passed"])
        data["checks"] = {"primary": True}
        self.assertEqual(list(mod.normalize_checks(data)), ["primary"])
        self.assertEqual(mod.normalize_checks({"checks": [None, {}, {"passed": True}]}), {})
        self.assertEqual(mod.normalize_checks({"total_score": 140}), {})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            mod.normalize_checks({"checks": [{"name": "duplicate", "ok": ok} for ok in (False, True)]})

    def test_threshold_gate_status_and_rules(self):
        data = {"score": 140, "checks": [{"name": "driver", "status": "PASS"}]}
        report = mod.evaluate_gate(data, "quick")
        self.assertTrue(report["ok"])
        self.assertEqual(report["reasons"], [])
        self.assertEqual(report["score"], 140.0)
        self.assertEqual(report["score_key"], "score")
        self.assertEqual(report["min_score"], 140.0)
        self.assertEqual(report["checks_count"], 1)
        self.assertEqual(report["checks_passed"], 1)
        self.assertFalse(report["is_partial"])
        failed = mod.evaluate_gate(dict(data, gate_status="FAIL"), "quick")
        self.assertFalse(failed["ok"])
        self.assertEqual(failed["reasons"], ["gate_status_not_pass"])
        data["score"] = 139.99
        low = mod.evaluate_gate(data, "quick")
        self.assertFalse(low["ok"])
        self.assertEqual(low["reasons"], ["score_below_threshold"])
        custom = {"quick": {"min_score": 139.99, "require_full": True}}
        self.assertTrue(mod.evaluate_gate(data, "quick", custom)["ok"])
        self.assertEqual(mod.GATE_RULES["quick"]["min_score"], 140.0)
        self.assertEqual(mod.evaluate_gate(data, "quick", {}), {
            "gate": "quick", "ok": False, "reasons": ["unknown_gate"],
        })

    def test_score_priority_and_missing_score(self):
        data = {"score": True, "total_score": "140", "final_score": 140,
                "score_total": 141, "max_score": 150, "total_max": 200, "checks": {"a": True}}
        report = mod.evaluate_gate(data, "quick")
        self.assertEqual(report["score_key"], "final_score")
        self.assertEqual(report["score"], 140.0)
        self.assertEqual(report["max_score"], 150.0)
        data["score"] = 0
        self.assertEqual(mod.evaluate_gate(data, "quick")["score"], 0.0)
        missing = mod.evaluate_gate({"score": float("inf"), "checks": {"a": True}}, "quick")
        self.assertFalse(missing["ok"])
        self.assertIsNone(missing["score"])
        self.assertIsNone(missing["score_key"])
        self.assertEqual(missing["reasons"], ["missing_score"])

    def test_partial_markers_and_empty_checks(self):
        data = {"score": 140, "checks": {"driver": True}}
        for changes in (
            {"only": ["blender"]}, {"filter": "blender"}, {"filtered": True},
            {"only_scenarios": ["blender"]}, {"mode": "only"}, {"checks": []},
            {"checks": {"ok": True, "missing": {"status": "[SKIP]"}}},
            {"checks": [{"name": "driver", "ok": True}, "[SKIP] blender"]},
            {"checks": [{"name": "driver", "ok": True}, {"status": "SKIP"}]},
            {"total_checks": 2},
        ):
            with self.subTest(changes=changes):
                report = mod.evaluate_gate({**data, **changes}, "quick")
                self.assertTrue(report["is_partial"])
                self.assertFalse(report["ok"])
                self.assertEqual(report["reasons"], ["partial_only_run_not_full_gate"])
        complete = dict(data, only=[], filter="", filtered=False, only_scenarios=[])
        self.assertTrue(mod.evaluate_gate(complete, "quick")["ok"])

    def test_compat_categories_allow_normal_quick_na(self):
        active = ["driver_runtime", "ptx_nvrtc", "math_libs", "nvml_telemetry",
                  "terminal_ux", "startup_cache", "diagnostics_safety", "isolation_reversibility"]
        heavy = ["app_llamacpp", "app_blender", "python_ai_ecosystem", "performance_parity"]
        categories = [
            {"id": name, "skipped": False, "status": "PASS", "checks": [
                {"name": "test_driver_runtime.exe" if name == "driver_runtime" else name,
                 "status": "PASS", "points": 15.0, "max_points": 15.0},
            ]} for name in active
        ]
        categories.extend({"id": name, "skipped": True, "status": "NA", "checks": []}
                          for name in heavy)
        data = {"mode": "quick", "selected_categories": active + heavy, "categories": categories,
                "total_score": 140.0, "total_max": 200.0, "total_applicable_max": 140.0}
        report = mod.evaluate_gate(data, "quick")
        self.assertTrue(report["ok"])
        self.assertEqual(report["checks_count"], 8)
        self.assertEqual(report["max_score"], 200.0)
        self.assertEqual(report["score_key"], "total_score")
        self.assertEqual(mod.normalize_checks(data)["driver_runtime/test_driver_runtime.exe"], {
            "passed": True, "score": 15.0, "max_score": 15.0, "status": "PASS",
        })
        subset = dict(data, selected_categories=active)
        self.assertFalse(mod.evaluate_gate(subset, "quick")["ok"])
        truncated = dict(data, categories=categories[1:])
        self.assertTrue(mod.evaluate_gate(truncated, "quick")["is_partial"])
        self.assertFalse(mod.evaluate_gate(data, "ai_ops")["ok"])

    def test_frontier_pass_with_partial_track_but_no_omitted_tracks(self):
        ids = ["new_math_dlls", "onnxruntime_cuda", "cupy_numba", "3dgs_hashgrid",
               "faiss_colmap", "torch_cu124_native"]
        tracks = [
            {"id": name, "status": "PASS", "score": cap, "max_score": cap,
             "checks": [{"name": "probe", "points": cap, "max_points": cap, "status": "PASS"}]}
            for name, cap in zip(ids, (20, 20, 15, 20, 15, 10))
        ]
        tracks[-1].update(status="PARTIAL", score=6.0, checks=[
            {"name": "probe", "points": 6, "max_points": 6, "status": "PASS"},
            {"name": "extra", "points": 0, "max_points": 4, "status": "FAIL"},
        ])
        data = {"suite": "frontier_cuda_ecosystems", "total_score": 96.0,
                "applicable_max": 100.0, "gate_status": "PASS", "tracks": tracks}
        report = mod.evaluate_gate(data, "frontier")
        self.assertTrue(report["ok"])
        self.assertEqual(report["checks_passed"], 6)
        self.assertEqual(report["checks_count"], 7)
        self.assertEqual(report["max_score"], 100.0)
        self.assertEqual(report["min_score"], 96.0)
        self.assertIn("new_math_dlls/probe", mod.normalize_checks(data))
        self.assertFalse(mod.evaluate_gate(dict(data, total_score=95.99), "frontier")["ok"])
        # This runner doesn't emit an "only" field. Keep the passing score to isolate coverage.
        tracks.pop()
        subset = mod.evaluate_gate(data, "frontier")
        self.assertFalse(subset["ok"])
        self.assertEqual(subset["reasons"], ["partial_only_run_not_full_gate"])

    def test_ai_ops_tracks(self):
        ids = ["sage_sparge_attn", "flash_infer_xformers", "fp8_quant_kernels",
               "ssm_fla", "liger_apex", "vision3d_ops"]
        data = {"suite": "ai_ops_high_frequency", "total_score": 100.0, "applicable_max": 100,
                "gate_status": "PASS", "tracks": [
                    {"id": name, "status": "PASS", "passed": 1, "total": 1,
                     "checks": [{"name": "op", "status": "PASS"}]} for name in ids
                ]}
        fp8 = data["tracks"][2]
        fp8.update(passed=2, total=2, checks={"fp8": {"passed": True}, "te": {"passed": True}})
        report = mod.evaluate_gate(data, "ai_ops")
        self.assertTrue(report["ok"])
        self.assertEqual(report["checks_passed"], 7)
        self.assertEqual(report["min_score"], 100.0)
        self.assertFalse(mod.evaluate_gate(dict(data, total_score=99.99), "ai_ops")["ok"])
        fp8["checks"].pop("te")
        self.assertFalse(mod.evaluate_gate(data, "ai_ops")["ok"])
        fp8["total"] = 1
        data["tracks"][0]["checks"] = []
        self.assertTrue(mod.evaluate_gate(data, "ai_ops")["is_partial"])

    def test_production_only_is_permitted_by_default(self):
        data = {"suite": "cuda-a770-production", "mode": "only", "prod_score": 30.0,
                "prod_applicable_max": 30.0, "prod_rubric_max": 100.0, "scenarios": [
                    {"id": "blender_studio", "status": "PASS", "points": 15, "max_points": 15,
                     "passed_checks": 9, "total_checks": 9},
                    {"id": "native_cuda_apps", "status": "PASS", "points": 15, "max_points": 15,
                     "passed_checks": 5, "total_checks": 5},
                ]}
        report = mod.evaluate_gate(data, "production")
        self.assertTrue(report["ok"])
        self.assertTrue(report["is_partial"])
        self.assertEqual(report["score_key"], "prod_score")
        self.assertEqual(report["score"], 30.0)
        self.assertEqual(report["checks_count"], 2)
        self.assertEqual(mod.normalize_checks(data)["blender_studio"]["score"], 15.0)
        self.assertFalse(mod.evaluate_gate(dict(data, prod_score=29.99), "production")["ok"])
        strict = {"production": {"min_score": 30.0, "require_full": True}}
        self.assertFalse(mod.evaluate_gate(data, "production", strict)["ok"])
        data["mode"] = "full"
        self.assertFalse(mod.evaluate_gate(data, "production", strict)["ok"])

    def test_pass_regression_and_fix(self):
        before = {"checks": {"driver": True, "startup": False, "other": True}}
        after = {"checks": {"other": True, "startup": True, "driver": {"status": "FAIL"}}}
        diff = mod.compare_scorecards(before, after)
        self.assertFalse(diff["ok"])
        self.assertEqual(diff["regressed_pass_to_fail"], ["driver"])
        self.assertEqual(diff["fixed_fail_to_pass"], ["startup"])
        self.assertEqual(diff["missing_in_candidate"], [])
        self.assertEqual(diff["added_in_candidate"], [])
        ignored = mod.compare_scorecards(before, after, ignored_checks=iter(["driver"]))
        self.assertTrue(ignored["ok"])
        self.assertEqual(ignored["regressed_pass_to_fail"], [])
        self.assertEqual(ignored["baseline_count"], 2)
        self.assertEqual(ignored["candidate_count"], 2)

    def test_missing_even_if_previously_failed_and_addition_only(self):
        smaller = {"results": {"same": True}}
        larger = {"results": {"same": True, "extra": False}}
        loss = mod.compare_scorecards(larger, smaller)
        self.assertFalse(loss["ok"])
        self.assertEqual(loss["missing_in_candidate"], ["extra"])
        self.assertEqual(loss["regressed_pass_to_fail"], [])
        gain = mod.compare_scorecards(smaller, larger)
        self.assertTrue(gain["ok"])
        self.assertEqual(gain["added_in_candidate"], ["extra"])
        self.assertEqual(gain["missing_in_candidate"], [])
        self.assertEqual(gain["fixed_fail_to_pass"], [])

    def test_score_drops_are_informational_and_normalized(self):
        def card(entries):
            return {"checks": [
                {"name": name, "score": score, "max_score": maximum, "status": "PASS"}
                for name, score, maximum in entries
            ]}

        before = card([("z", 100, 100), ("exact", 100, 100), ("a", 10, 10),
                       ("rescaled", 20, 20), ("raw", 4, None), ("larger_max", 8, 10)])
        after = card([("z", 94.99, 100), ("exact", 95, 100), ("a", 9, None),
                      ("rescaled", 10, 10), ("raw", 1, None), ("larger_max", 8, 20)])
        diff = mod.compare_scorecards(before, after)
        self.assertTrue(diff["ok"])
        self.assertEqual(diff["score_drop"], [
            ("a", 10.0, 9.0), ("exact", 100.0, 95.0), ("raw", 4.0, 1.0),
            ("rescaled", 20.0, 10.0), ("z", 100.0, 94.99),
        ])
        self.assertEqual(diff["score_drop_warn"], ["a", "larger_max", "z"])
        self.assertEqual(diff["regressed_pass_to_fail"], [])
        ignored = mod.compare_scorecards(before, after, ignored_checks=["a", "z"])
        self.assertEqual(ignored["score_drop_warn"], ["larger_max"])
        self.assertEqual([t[0] for t in ignored["score_drop"]], ["exact", "raw", "rescaled"])

    def test_order_is_deterministic_and_ignored_names_excluded_everywhere(self):
        before = {"checks": {"z": True, "y": False, "x": True, "w": True, "v": False,
                             "u": False, "ignore_removed": True, "ignore_fix": False}}
        after = {"checks": {"x": False, "q": True, "z": False, "b": False, "u": True,
                            "y": True, "ignore_added": True, "ignore_fix": True}}
        ignored = ["ignore_added", "ignore_removed", "ignore_fix"]
        first = mod.compare_scorecards(before, after, ignored_checks=ignored)
        self.assertEqual(first["regressed_pass_to_fail"], ["x", "z"])
        self.assertEqual(first["fixed_fail_to_pass"], ["u", "y"])
        self.assertEqual(first["missing_in_candidate"], ["v", "w"])
        self.assertEqual(first["added_in_candidate"], ["b", "q"])
        self.assertEqual(first["baseline_count"], 6)
        self.assertEqual(first["candidate_count"], 6)
        for card in (before, after):
            card["checks"] = dict(reversed(card["checks"].items()))
        second = mod.compare_scorecards(before, after, ignored_checks=reversed(ignored))
        self.assertEqual(first, second)

    def test_invalid_api_inputs(self):
        with self.assertRaisesRegex(TypeError, "dict"):
            mod.normalize_checks([])
        with self.assertRaisesRegex(TypeError, "dict"):
            mod.compare_scorecards({}, None)
        with self.assertRaisesRegex(TypeError, "ignored_checks"):
            mod.compare_scorecards({}, {}, ignored_checks="abc")
        with self.assertRaisesRegex(ValueError, "min_score"):
            mod.evaluate_gate({}, "quick", {"quick": {"min_score": True}})
        with self.assertRaisesRegex(TypeError, "require_full"):
            mod.evaluate_gate({}, "quick", {"quick": {"min_score": 140, "require_full": "yes"}})

    def test_score_drop_warn_boundary_and_float_tolerance(self):
        def card(score):
            return {"checks": {"probe": {"score": score, "max_score": 1.0, "passed": True}}}

        baseline = card(1.0)
        for score, expected in (
            (0.950001, []),
            (0.95, []),  # 1.0 - 0.95 rounds just above 0.05.
            (0.95 - 5e-13, []),
            (0.95 - 2e-12, ["probe"]),
            (0.949999, ["probe"]),
        ):
            with self.subTest(score=score):
                report = mod.compare_scorecards(baseline, card(score))
                self.assertTrue(report["ok"])
                self.assertEqual(report["score_drop"], [("probe", 1.0, score)])
                self.assertEqual(report["score_drop_warn"], expected)

    def test_mixed_check_values(self):
        card = {"checks": {
            "bool": True, "zero": 0, "partial": 0.75, "text": "pass",
            "nested": {"ok": False, "points": 3, "max_points": 3},
            "invalid_status": {"status": ["PASS"], "score": 10},
            "null": None, "array": [True], "empty": {}, "infinite": float("inf"),
            "invalid_score": {"score": "1"}, "invalid_flag": {"passed": "false", "score": 1},
            "invalid_ok": {"ok": 0, "points": 3, "max_points": 3},
        }}
        checks = mod.normalize_checks(card)
        self.assertEqual({name for name, row in checks.items() if row["passed"]},
                         {"bool", "partial", "text"})
        self.assertIsNone(checks["bool"]["score"])
        self.assertEqual(checks["zero"]["score"], 0.0)
        self.assertEqual(checks["partial"]["score"], 0.75)
        self.assertEqual(checks["nested"]["max_score"], 3.0)
        self.assertFalse(checks["invalid_status"]["passed"])
        self.assertFalse(checks["invalid_flag"]["passed"])
        self.assertFalse(checks["invalid_ok"]["passed"])
        for name in ("null", "array", "empty", "infinite", "invalid_score"):
            self.assertNotIn(name, checks)
        baseline = {"checks": {"bool": True, "null": True, "invalid_flag": True, "invalid_ok": True}}
        diff = mod.compare_scorecards(baseline, card)
        self.assertFalse(diff["ok"])
        self.assertEqual(diff["missing_in_candidate"], ["null"])
        self.assertEqual(diff["regressed_pass_to_fail"], ["invalid_flag", "invalid_ok"])

    def test_gate_status_case_and_whitespace(self):
        data = {"score": 140, "checks": {"driver": True}}
        for status in ("PASS", "pass", "Pass", "\t pAsS \r\n"):
            with self.subTest(status=status):
                report = mod.evaluate_gate(dict(data, gate_status=status), "quick")
                self.assertTrue(report["ok"])
                self.assertEqual(report["gate_status"], "PASS")
                self.assertEqual(report["reasons"], [])
        for status in (" fail ", "Pa ss", "PASS_WITH_WARNINGS", "[PASS]", "  ", None, 1):
            with self.subTest(status=status):
                report = mod.evaluate_gate(dict(data, gate_status=status), "quick")
                self.assertFalse(report["ok"])
                self.assertEqual(report["reasons"], ["gate_status_not_pass"])
        self.assertEqual(mod.evaluate_gate(dict(data, gate_status=" fail "), "quick")["gate_status"], "FAIL")
        self.assertTrue(mod.evaluate_gate(data, "quick")["ok"])

    def test_compare_1000_checks_under_half_second(self):
        baseline = {"checks": {
            f"op_{i:04d}": {"status": "PASS", "score": 10, "max_score": 10}
            for i in range(1000)
        }}
        candidate = {"checks": {
            f"op_{i:04d}": {"passed": i % 100 != 0, "score": 9 if i % 100 == 0 else 10,
                            "max_score": 10}
            for i in reversed(range(1000))
        }}
        start = time.perf_counter()
        report = mod.compare_scorecards(baseline, candidate)
        elapsed = time.perf_counter() - start
        self.assertLess(elapsed, 0.5)
        self.assertEqual(report["baseline_count"], 1000)
        self.assertEqual(report["candidate_count"], 1000)
        self.assertFalse(report["ok"])
        expected = [f"op_{i:04d}" for i in range(0, 1000, 100)]
        self.assertEqual(report["regressed_pass_to_fail"], expected)
        self.assertEqual(report["score_drop_warn"], expected)
        self.assertEqual(report["score_drop"], [(name, 10.0, 9.0) for name in expected])

    def test_identical_scorecards_are_unchanged(self):
        card = {"tracks": [
            {"id": "math", "checks": [
                {"name": "probe", "status": "PASS", "points": 7, "max_points": 7},
                {"name": "optional", "status": "SKIP"},
            ]},
            {"id": "runtime", "checks": {"probe": {"status": "FAIL", "score": 0}}},
        ]}
        snapshot = deepcopy(card)
        for candidate in (card, deepcopy(card)):
            for ignored in ((), ("math/optional",)):
                with self.subTest(same_object=candidate is card, ignored=ignored):
                    report = mod.compare_scorecards(card, candidate, ignored_checks=ignored)
                    self.assertTrue(report["ok"])
                    self.assertEqual(report["baseline_count"], 3 - len(ignored))
                    self.assertEqual(report["candidate_count"], report["baseline_count"])
                    for key in ("missing_in_candidate", "added_in_candidate", "regressed_pass_to_fail",
                                "fixed_fail_to_pass", "score_drop", "score_drop_warn"):
                        self.assertEqual(report[key], [], key)
                    self.assertEqual(card, snapshot)
                    self.assertEqual(candidate, snapshot)


if __name__ == "__main__":
    unittest.main()
