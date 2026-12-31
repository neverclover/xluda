"""Offline CPU tests for the release capability matrix contract."""

import importlib.util
import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from time import perf_counter


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/api_contract_matrix.py"
spec = importlib.util.spec_from_file_location("_reliability_api_contract_matrix", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def matrix(*entries):
    return {"schema_version": 1, "capabilities": list(entries)}


def exact(api):
    return {"api": api, "tier": "tier1_exact", "evidence_tests": ["test_stream_order"]}


def emulated(api):
    return {
        "api": api,
        "tier": "tier2_emulation",
        "status": "partial",
        "evidence_tests": ["test_fp8_rounding"],
        "semantic_caveats": ["Intermediate products use FP16 rounding."],
        "opt_out_env": "FOO=0",
    }


def unsupported(api):
    return {
        "api": api,
        "tier": "tier3_unsupported",
        "status": "implemented",
        "unsupported_reason": "Missing access control causes NOT_SUPPORTED.",
        "error_behavior": "NOT_SUPPORTED (10)",
    }


class ValidateMatrixTests(unittest.TestCase):
    def test_representative_matrix_including_implemented_tier3(self):
        release = matrix(
            exact("cuMemcpyHtoD"), emulated("cublasGemmEx"), unsupported("cuMemSetAccess")
        )
        result = mod.validate_matrix(release)
        self.assertIs(result["ok"], True)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["warnings"], [])
        self.assertEqual(result["entry_count"], 3)
        self.assertEqual(
            result["tier_counts"],
            {"tier1_exact": 1, "tier2_emulation": 1, "tier3_unsupported": 1},
        )

    def test_bad_root_version_and_capabilities(self):
        result = mod.validate_matrix(None)
        self.assertIs(result["ok"], False)
        self.assertEqual(result["errors"], ["matrix_not_dict"])
        self.assertEqual(result["entry_count"], 0)
        self.assertEqual(sum(result["tier_counts"].values()), 0)
        for version in (2, True, "1", None):
            with self.subTest(version=version):
                result = mod.validate_matrix({"schema_version": version, "capabilities": []})
                self.assertIs(result["ok"], False)
                self.assertEqual(result["errors"], ["unsupported_schema_version"])
        result = mod.validate_matrix({"capabilities": {}})
        self.assertIs(result["ok"], False)
        self.assertEqual(
            result["errors"], ["unsupported_schema_version", "capabilities_not_list"]
        )
        self.assertEqual(result["entry_count"], 0)

    def test_invalid_entries_keep_locations_and_counts(self):
        result = mod.validate_matrix(matrix(None, exact("  "), {"api": "B", "tier": []}, {}))
        self.assertIs(result["ok"], False)
        self.assertEqual(result["entry_count"], 3)
        self.assertEqual(result["tier_counts"]["tier1_exact"], 1)
        self.assertIn("entry_not_dict_at_0", result["errors"])
        self.assertIn("invalid_api_at_1", result["errors"])
        self.assertIn("invalid_tier:B", result["errors"])
        self.assertIn("invalid_api_at_3", result["errors"])
        self.assertIn("invalid_tier:at_3", result["errors"])

    def test_duplicate_stripped_name_across_tiers(self):
        result = mod.validate_matrix(matrix(exact(" A "), emulated("A")))
        self.assertIs(result["ok"], False)
        self.assertEqual(result["errors"], ["duplicate_api:A"])
        self.assertEqual(result["entry_count"], 2)

    def test_required_fields_cannot_be_missing(self):
        for factory, field, code in (
            (exact, "evidence_tests", "tier1_requires_evidence_tests"),
            (emulated, "opt_out_env", "tier2_requires_opt_out_env"),
            (emulated, "semantic_caveats", "tier2_requires_semantic_caveats"),
            (emulated, "evidence_tests", "tier2_requires_evidence_tests"),
            (unsupported, "unsupported_reason", "tier3_requires_unsupported_reason"),
            (unsupported, "error_behavior", "tier3_requires_error_behavior"),
        ):
            with self.subTest(tier=factory.__name__, field=field):
                entry = factory("A")
                del entry[field]
                result = mod.validate_matrix(matrix(entry))
                self.assertIs(result["ok"], False)
                self.assertEqual(result["errors"], [f"{code}:A"])

    def test_lists_require_at_least_one_item_and_all_nonblank_strings(self):
        for factory, field in (
            (exact, "evidence_tests"),
            (emulated, "semantic_caveats"),
            (emulated, "evidence_tests"),
        ):
            for invalid in ([], "one", [""], ["one", "  "], ["one", 2]):
                with self.subTest(tier=factory.__name__, field=field, invalid=invalid):
                    entry = factory("A")
                    entry[field] = invalid
                    result = mod.validate_matrix(matrix(entry))
                    self.assertIs(result["ok"], False)
                    self.assertIn(field, result["errors"][0])

    def test_required_strings_and_opt_out_without_assignment(self):
        for factory, field in (
            (emulated, "opt_out_env"),
            (unsupported, "unsupported_reason"),
            (unsupported, "error_behavior"),
        ):
            for invalid in ("", "  ", 10):
                with self.subTest(field=field, invalid=invalid):
                    entry = factory("A")
                    entry[field] = invalid
                    result = mod.validate_matrix(matrix(entry))
                    self.assertIs(result["ok"], False)
                    self.assertIn(field, result["errors"][0])
        entry = emulated("A")
        entry["opt_out_env"] = "DISABLE_EMULATION"
        self.assertIs(mod.validate_matrix(matrix(entry))["ok"], True)

    def test_exact_forbids_caveats(self):
        entry = exact("A")
        entry["semantic_caveats"] = ["Rounding differs."]
        result = mod.validate_matrix(matrix(entry))
        self.assertIs(result["ok"], False)
        self.assertEqual(result["errors"], ["tier1_cannot_have_semantic_caveats:A"])
        entry["semantic_caveats"] = []
        self.assertIs(mod.validate_matrix(matrix(entry))["ok"], True)

    def test_tier3_allows_error_tests_but_forbids_opt_out(self):
        entry = unsupported("A")
        entry["evidence_tests"] = ["test_returns_not_supported"]
        self.assertIs(mod.validate_matrix(matrix(entry))["ok"], True)
        entry["opt_out_env"] = "FOO=0"
        result = mod.validate_matrix(matrix(entry))
        self.assertIs(result["ok"], False)
        self.assertEqual(result["errors"], ["tier3_must_not_declare_opt_out_env:A"])

    def test_status_consistency(self):
        result = mod.validate_matrix(matrix(dict(exact("A"), status="planned")))
        self.assertIs(result["ok"], False)
        self.assertEqual(result["errors"], ["planned_api_cannot_be_tier1_exact:A"])
        result = mod.validate_matrix(matrix(dict(unsupported("B"), status="planned")))
        self.assertIs(result["ok"], True)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["warnings"], ["tier3_status_planned:B"])
        result = mod.validate_matrix(matrix(dict(emulated("C"), status="unknown_status")))
        self.assertIs(result["ok"], False)
        self.assertEqual(result["errors"], ["invalid_status:C"])


class DiffMatricesTests(unittest.TestCase):
    def test_identical_releases_are_unchanged_and_inputs_are_preserved(self):
        original = matrix(emulated(" Z "), exact("A"), unsupported("B"))
        old, new = deepcopy(original), deepcopy(original)
        self.assertIs(mod.validate_matrix(old)["ok"], True)
        diff = mod.diff_matrices(old, new)
        self.assertIs(diff["ok"], True)
        for field, value in diff.items():
            if field != "ok":
                self.assertEqual(value, [], field)
        self.assertEqual(old, original)
        self.assertEqual(new, original)

    def test_all_three_downgrades_block(self):
        for previous, current in (
            (exact, emulated),
            (emulated, unsupported),
            (exact, unsupported),
        ):
            old, new = previous("A"), current("A")
            with self.subTest(previous=old["tier"], current=new["tier"]):
                diff = mod.diff_matrices(matrix(old), matrix(new))
                change = {"api": "A", "from": old["tier"], "to": new["tier"]}
                self.assertEqual(diff["tier_changes"], [change])
                self.assertEqual(diff["tier_regressions"], [change])
                self.assertEqual(diff["tier_promotions"], [])
                self.assertEqual(diff["opt_out_removed_on_tier2"], [])
                self.assertIs(diff["ok"], False)

    def test_all_three_upgrades_pass(self):
        for previous, current in (
            (unsupported, exact),
            (emulated, exact),
            (unsupported, emulated),
        ):
            old, new = previous("A"), current("A")
            with self.subTest(previous=old["tier"], current=new["tier"]):
                diff = mod.diff_matrices(matrix(old), matrix(new))
                change = {"api": "A", "from": old["tier"], "to": new["tier"]}
                self.assertEqual(diff["tier_changes"], [change])
                self.assertEqual(diff["tier_promotions"], [change])
                self.assertEqual(diff["tier_regressions"], [])
                self.assertEqual(diff["opt_out_removed_on_tier2"], [])
                self.assertIs(diff["ok"], True)

    def test_additions_pass_removals_block(self):
        old = matrix(exact(" A "))
        new = matrix(unsupported("Z"), exact("A"), emulated("B"))
        diff = mod.diff_matrices(old, new)
        self.assertEqual(diff["added_apis"], ["B", "Z"])
        self.assertEqual(diff["removed_apis"], [])
        self.assertEqual(diff["tier_changes"], [])
        self.assertIs(diff["ok"], True)
        diff = mod.diff_matrices(new, old)
        self.assertEqual(diff["removed_apis"], ["B", "Z"])
        self.assertEqual(diff["added_apis"], [])
        self.assertEqual(diff["tier_regressions"], [])
        self.assertIs(diff["ok"], False)

    def test_continuing_tier2_with_deleted_or_empty_opt_out_blocks(self):
        baseline = matrix(emulated("A"))
        deleted = emulated("A")
        del deleted["opt_out_env"]
        for entry in (deleted, dict(deleted, opt_out_env=""), dict(deleted, opt_out_env="  ")):
            with self.subTest(entry=entry):
                diff = mod.diff_matrices(baseline, matrix(entry))
                self.assertEqual(diff["opt_out_removed_on_tier2"], ["A"])
                self.assertEqual(diff["tier_changes"], [])
                self.assertEqual(diff["opt_out_changes"], [])
                self.assertIs(diff["ok"], False)

    def test_tier2_switch_replacement_is_nonblocking(self):
        old = matrix(emulated("A"))
        new = matrix(dict(emulated("A"), opt_out_env="OTHER=0"))
        diff = mod.diff_matrices(old, new)
        self.assertEqual(diff["opt_out_removed_on_tier2"], [])
        self.assertEqual(
            diff["opt_out_changes"], [{"api": "A", "from": "FOO=0", "to": "OTHER=0"}]
        )
        self.assertEqual(diff["tier_changes"], [])
        self.assertIs(diff["ok"], True)

    def test_notes_added_ignores_order_duplicates_and_whitespace(self):
        old = matrix(dict(exact("A"), notes=["first", "second"]), exact("B"))
        new = matrix(
            dict(exact("A"), notes=["second", " first ", "first", " "]),
            dict(exact("B"), notes="New evidence"),
        )
        diff = mod.diff_matrices(old, new)
        self.assertEqual(diff["notes_added"], ["B"])
        self.assertIs(diff["ok"], True)

    def test_every_diff_list_is_sorted_independent_of_input_order(self):
        old, new = [], []
        for prefix in ("Z", "A"):
            old.extend(
                [
                    exact(prefix + "Removed"),
                    exact(prefix + "Down"),
                    unsupported(prefix + "Up"),
                    emulated(prefix + "Lost"),
                    emulated(prefix + "Changed"),
                ]
            )
            new.extend(
                [
                    exact(prefix + "Added"),
                    emulated(prefix + "Down"),
                    dict(exact(prefix + "Up"), notes=["New evidence"]),
                    dict(emulated(prefix + "Lost"), opt_out_env=""),
                    dict(emulated(prefix + "Changed"), opt_out_env="OTHER=0"),
                ]
            )
        diff = mod.diff_matrices(matrix(*old), matrix(*new))
        self.assertEqual(diff, mod.diff_matrices(matrix(*reversed(old)), matrix(*new)))
        self.assertEqual(diff, mod.diff_matrices(matrix(*old), matrix(*reversed(new))))
        self.assertEqual(diff["notes_added"], ["AUp", "ZUp"])
        for field, items in diff.items():
            if isinstance(items, list):
                with self.subTest(field=field):
                    self.assertGreaterEqual(len(items), 2)
                    names = [item["api"] if isinstance(item, dict) else item for item in items]
                    self.assertEqual(names, sorted(names))

    def test_unlocatable_entries_are_skipped(self):
        diff = mod.diff_matrices(
            matrix(None, {}, exact("  "), exact("A")),
            matrix(exact("A"), [], emulated(42)),
        )
        self.assertEqual(diff["added_apis"], [])
        self.assertEqual(diff["removed_apis"], [])
        self.assertEqual(diff["tier_changes"], [])
        self.assertIs(diff["ok"], True)

    def test_invalid_diff_containers_identify_the_bad_input(self):
        for invalid in (None, [], {}, {"capabilities": "bad"}):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "baseline.*capabilities"):
                    mod.diff_matrices(invalid, matrix())
                with self.assertRaisesRegex(ValueError, "candidate.*capabilities"):
                    mod.diff_matrices(matrix(), invalid)


class MatrixBoundaryTests(unittest.TestCase):
    def test_invalid_middle_element_in_required_and_optional_lists(self):
        for factory, field in (
            (exact, "evidence_tests"),
            (emulated, "evidence_tests"),
            (emulated, "semantic_caveats"),
            (unsupported, "evidence_tests"),
            (unsupported, "semantic_caveats"),
        ):
            for invalid in ("  ", 7, None):
                with self.subTest(tier=factory.__name__, field=field, invalid=invalid):
                    entry = factory("cuExample")
                    entry[field] = ["first", invalid, "last"]
                    result = mod.validate_matrix(matrix(entry))
                    self.assertIs(result["ok"], False)
                    self.assertEqual(len(result["errors"]), 1)
                    self.assertIn(field, result["errors"][0])
                    self.assertTrue(result["errors"][0].endswith(":cuExample"))
        for values in ([], ["verified"]):
            entry = dict(unsupported("cuExample"), evidence_tests=values, semantic_caveats=values)
            self.assertIs(mod.validate_matrix(matrix(entry))["ok"], True)

    def test_whitespace_only_api_is_invalid_on_its_own(self):
        for name in ("  ", "\t\n", "\u3000"):
            with self.subTest(name=name):
                result = mod.validate_matrix(matrix(exact(name)))
                self.assertIs(result["ok"], False)
                self.assertEqual(result["errors"], ["invalid_api_at_0"])

    def test_validate_and_diff_1000_apis_under_half_a_second(self):
        names = [f"cuExample{i:04d}" for i in range(1000)]
        old = matrix(*(emulated(name) for name in names))
        new = matrix(*(exact(name) for name in reversed(names)))

        start = perf_counter()
        before = mod.validate_matrix(old)
        after = mod.validate_matrix(new)
        diff = mod.diff_matrices(old, new)
        elapsed = perf_counter() - start

        for report in (before, after):
            self.assertIs(report["ok"], True)
            self.assertEqual(report["entry_count"], 1000)
        self.assertIs(diff["ok"], True)
        self.assertEqual([item["api"] for item in diff["tier_promotions"]], names)
        self.assertLess(elapsed, 0.5)

    def test_promotions_cannot_offset_regressions_in_the_same_release(self):
        old = matrix(unsupported("C"), exact("B"), emulated("A"), exact("D"))
        new = matrix(exact("A"), unsupported("B"), emulated("C"), exact("D"))
        diff = mod.diff_matrices(old, new)
        up_a = {"api": "A", "from": "tier2_emulation", "to": "tier1_exact"}
        down_b = {"api": "B", "from": "tier1_exact", "to": "tier3_unsupported"}
        up_c = {"api": "C", "from": "tier3_unsupported", "to": "tier2_emulation"}
        self.assertEqual(diff["tier_promotions"], [up_a, up_c])
        self.assertEqual(diff["tier_regressions"], [down_b])
        self.assertEqual(diff["tier_changes"], [up_a, down_b, up_c])
        self.assertEqual(diff["removed_apis"], [])
        self.assertEqual(diff["opt_out_removed_on_tier2"], [])
        self.assertIs(diff["ok"], False)

    def test_all_reports_round_trip_through_json(self):
        old = matrix(
            exact("removed"),
            exact("down"),
            unsupported("up"),
            emulated("lost"),
            emulated("changed"),
        )
        new = matrix(
            dict(unsupported("added"), status="planned"),
            emulated("down"),
            dict(exact("up"), notes=["New coverage"]),
            dict(emulated("lost"), opt_out_env=""),
            dict(emulated("changed"), opt_out_env="NEW=0"),
        )
        reports = {
            "valid": mod.validate_matrix(old),
            "diagnostics": mod.validate_matrix(new),
            "invalid_root": mod.validate_matrix(None),
            "changes": mod.diff_matrices(old, new),
            "unchanged": mod.diff_matrices(old, old),
        }
        self.assertEqual(reports["diagnostics"]["warnings"], ["tier3_status_planned:added"])
        self.assertEqual(reports["diagnostics"]["errors"], ["tier2_requires_opt_out_env:lost"])
        for name, report in reports.items():
            with self.subTest(report=name):
                self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)


if __name__ == "__main__":
    unittest.main()
