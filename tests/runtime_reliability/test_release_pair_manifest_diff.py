"""Unit tests for the release manifest comparison helpers."""

from __future__ import annotations

import copy
import json
import random
import unittest

from tools.release_pair_manifest_diff import (
    MANIFEST_IGNORE_KEYS,
    canonical_payload_manifest,
    check_zip_staging_leaks,
    diff_manifests,
    is_reproducible_pair,
    normalize_manifest_for_repro,
    validate_manifest_file_uniqueness_case_insensitive,
)


def digest(letter: str) -> str:
    return letter * 64


def manifest(files: dict | None = None, **extra: object) -> dict:
    value = {
        "format_version": 1,
        "commit": "abc123",
        "compiler_info": {"name": "cl", "version": "19"},
        "created_utc": "2027-01-01T00:00:00Z",
        "oneapi_runtime_note": "runtime",
        "files": files if files is not None else {},
    }
    value.update(extra)
    return value


class ReleasePairManifestDiffTests(unittest.TestCase):
    def test_ignore_constant_and_created_timestamp(self) -> None:
        self.assertEqual(MANIFEST_IGNORE_KEYS, ("created_utc",))
        first = manifest(created_utc="one")
        second = manifest(created_utc="two")
        result = is_reproducible_pair(first, second)
        self.assertTrue(result["reproducible"])
        self.assertEqual(result["reasons"], [])

    def test_commit_difference_is_metadata_difference_only(self) -> None:
        first = manifest({"bin/a": {"sha256": digest("a"), "bytes": 4}})
        second = copy.deepcopy(first)
        second["commit"] = "def456"
        result = is_reproducible_pair(first, second)
        self.assertFalse(result["reproducible"])
        self.assertTrue("top_key_differs:commit" in result["reasons"])
        self.assertTrue(result["payload_files_identical"])
        self.assertEqual(result["file_changed_count"], 0)

    def test_file_sha_difference_breaks_payload_identity(self) -> None:
        first = manifest({"a": {"sha256": digest("a"), "bytes": 1}})
        second = manifest({"a": {"sha256": digest("b"), "bytes": 1}})
        result = is_reproducible_pair(first, second)
        self.assertFalse(result["payload_files_identical"])
        self.assertTrue("files_differs" in result["reasons"])
        self.assertEqual(result["file_changed_count"], 1)

    def test_sha_case_is_normalized_and_record_extras_are_ignored(self) -> None:
        first = manifest({"a": {"sha256": digest("A"), "bytes": 2, "future": "x"}})
        second = manifest({"a": {"sha256": digest("a"), "bytes": 2, "other": 9}})
        normalized = canonical_payload_manifest(first)
        self.assertEqual(normalized["files"]["a"], {"sha256": digest("a"), "bytes": 2})
        self.assertTrue(is_reproducible_pair(first, second)["reproducible"])

    def test_canonicalization_does_not_mutate_input_and_alias_matches(self) -> None:
        source = manifest({"a": {"sha256": digest("c"), "bytes": 0, "ignored": []}})
        before = copy.deepcopy(source)
        self.assertEqual(canonical_payload_manifest(source), normalize_manifest_for_repro(source))
        self.assertEqual(source, before)

    def test_invalid_files_mapping_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            canonical_payload_manifest(manifest(files=[]))

    def test_invalid_negative_bytes_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            canonical_payload_manifest(manifest({"a": {"sha256": digest("a"), "bytes": -1}}))

    def test_invalid_boolean_bytes_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            canonical_payload_manifest(manifest({"a": {"sha256": digest("a"), "bytes": True}}))

    def test_invalid_sha_shape_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            canonical_payload_manifest(manifest({"a": {"sha256": "not-a-digest", "bytes": 1}}))

    def test_diff_counts_added_removed_sha_and_bytes_changes(self) -> None:
        base = manifest(
            {
                "same": {"sha256": digest("a"), "bytes": 1},
                "sha_only": {"sha256": digest("b"), "bytes": 2},
                "bytes_only": {"sha256": digest("c"), "bytes": 3},
                "both": {"sha256": digest("d"), "bytes": 4},
                "removed": {"sha256": digest("e"), "bytes": 5},
            }
        )
        target = manifest(
            {
                "same": {"sha256": digest("a"), "bytes": 1},
                "sha_only": {"sha256": digest("f"), "bytes": 2},
                "bytes_only": {"sha256": digest("c"), "bytes": 8},
                "both": {"sha256": digest("f"), "bytes": 9},
                "added": {"sha256": digest("e"), "bytes": 6},
            }
        )
        result = diff_manifests(base, target)
        self.assertEqual(result["added"], ["added"])
        self.assertEqual(result["removed"], ["removed"])
        self.assertEqual(result["changed"], ["both", "bytes_only", "sha_only"])
        self.assertEqual(result["sha_changed_count"], 2)
        self.assertEqual(result["bytes_changed_count"], 2)
        self.assertEqual(result["summary"], {"added": 1, "removed": 1, "changed": 3, "total_files_base": 5, "total_files_target": 5})

    def test_path_rules_use_first_match_and_count_unclassified(self) -> None:
        base = manifest({"bin/old.dll": {"sha256": digest("a"), "bytes": 1}, "keep": {"sha256": digest("b"), "bytes": 1}})
        target = manifest({"bin/new.dll": {"sha256": digest("c"), "bytes": 1}, "bin/old.dll": {"sha256": digest("d"), "bytes": 1}, "src/new": {"sha256": digest("e"), "bytes": 1}})
        rules = [
            {"category": "binary", "prefix": "bin/"},
            {"category": "specific", "exact": "bin/old.dll"},
            {"category": "source", "prefix": "src/"},
        ]
        result = diff_manifests(base, target, path_rules=rules)
        self.assertEqual(result["by_category"]["binary"]["removed"], [])
        self.assertEqual(result["by_category"]["binary"]["changed"], ["bin/old.dll"])
        self.assertEqual(result["by_category"]["binary"]["added"], ["bin/new.dll"])
        self.assertEqual(result["by_category"]["source"]["added"], ["src/new"])
        self.assertEqual(result["by_category"]["unclassified"]["removed"], ["keep"])
        self.assertEqual(result["unclassified_count"], 1)
        self.assertTrue("specific" not in result["by_category"])

    def test_path_rule_requires_unique_nonempty_categories(self) -> None:
        with self.assertRaises(ValueError):
            diff_manifests(manifest(), manifest(), path_rules=[{"category": ""}])
        with self.assertRaises(ValueError):
            diff_manifests(manifest(), manifest(), path_rules=[{"category": "x"}, {"category": "x"}])

    def test_path_rule_all_matchers_must_match(self) -> None:
        base = manifest({"pkg/a.dll": {"sha256": digest("a"), "bytes": 1}})
        target = manifest({"pkg/a.dll": {"sha256": digest("b"), "bytes": 1}})
        rule = {"category": "selected", "prefix": "pkg/", "suffix": ".dll", "exact": "pkg/a.dll"}
        result = diff_manifests(base, target, path_rules=(rule,))
        self.assertEqual(result["by_category"]["selected"]["changed"], ["pkg/a.dll"])

    def test_case_insensitive_uniqueness_uses_full_relative_path(self) -> None:
        files = {
            "bin/A.dll": {"sha256": digest("a"), "bytes": 1},
            "bin/a.dll": {"sha256": digest("b"), "bytes": 1},
            "tools/a.dll": {"sha256": digest("c"), "bytes": 1},
        }
        conflicts = validate_manifest_file_uniqueness_case_insensitive(manifest(files))
        self.assertEqual(conflicts, ['"bin/A.dll" != "bin/a.dll"'])

    def test_staging_leaks_report_patterns_and_unsafe_paths(self) -> None:
        files = {
            "pkg/__pycache__/x.pyc": {"sha256": digest("a"), "bytes": 1},
            "bin/test_x.exe": {"sha256": digest("b"), "bytes": 1},
            ".env.local": {"sha256": digest("c"), "bytes": 1},
            "../outside": {"sha256": digest("d"), "bytes": 1},
            "bad\\name.dll": {"sha256": digest("e"), "bytes": 1},
            "lib/item.a770bin": {"sha256": digest("f"), "bytes": 1},
        }
        findings = check_zip_staging_leaks(manifest(files))
        self.assertTrue("LEAK_PATTERN:pkg/__pycache__/x.pyc" in findings)
        self.assertTrue("LEAK_PATTERN:bin/test_x.exe" in findings)
        self.assertTrue("LEAK_PATTERN:.env.local" in findings)
        self.assertTrue("LEAK_PATTERN:lib/item.a770bin" in findings)
        self.assertTrue("UNSAFE_PATH:../outside" in findings)
        self.assertTrue("UNSAFE_PATH:bad\\name.dll" in findings)

    def test_staging_leaks_detect_absolute_and_dot_env_paths(self) -> None:
        files = {
            "/absolute/file": {"sha256": digest("a"), "bytes": 1},
            "config/.env": {"sha256": digest("b"), "bytes": 1},
            "cache/x.pyo": {"sha256": digest("c"), "bytes": 1},
        }
        findings = check_zip_staging_leaks(manifest(files))
        self.assertTrue("UNSAFE_PATH:/absolute/file" in findings)
        self.assertTrue("LEAK_PATTERN:config/.env" in findings)
        self.assertTrue("LEAK_PATTERN:cache/x.pyo" in findings)

    def test_reasons_are_sorted_and_generic_top_level_keys_are_checked(self) -> None:
        first = manifest(extra_field=1)
        second = manifest(extra_field=2, another_field=3)
        result = is_reproducible_pair(first, second)
        self.assertEqual(result["reasons"], sorted(result["reasons"]))
        self.assertTrue("top_key_differs:extra_field" in result["reasons"])
        self.assertTrue("top_key_differs:another_field" in result["reasons"])

    def test_missing_top_level_key_differs_from_none(self) -> None:
        first = manifest(marker=None)
        second = manifest()
        result = is_reproducible_pair(first, second)
        self.assertTrue("top_key_differs:marker" in result["reasons"])

    def test_random_seed_matches_independent_naive_reference(self) -> None:
        generator = random.Random(20270102)
        paths = [f"dir/{index}.bin" for index in range(12)]
        first_files = {}
        second_files = {}
        for path in paths:
            first_files[path] = {"sha256": digest(generator.choice("abcdef")), "bytes": generator.randrange(20)}
            if generator.random() < 0.7:
                second_files[path] = {"sha256": digest(generator.choice("abcdef")), "bytes": generator.randrange(20)}
        second_files["new.bin"] = {"sha256": digest("f"), "bytes": 4}
        first = manifest(first_files)
        second = manifest(second_files)
        expected_added = sorted(set(second_files) - set(first_files))
        expected_removed = sorted(set(first_files) - set(second_files))
        expected_changed = sorted(
            path for path in set(first_files) & set(second_files) if first_files[path] != second_files[path]
        )
        result = diff_manifests(first, second)
        self.assertEqual(result["added"], expected_added)
        self.assertEqual(result["removed"], expected_removed)
        self.assertEqual(result["changed"], expected_changed)
        self.assertEqual(result["summary"]["changed"], len(expected_changed))

    def test_empty_diff_has_compact_categories(self) -> None:
        result = diff_manifests(manifest(), manifest(), path_rules=[{"category": "unused"}])
        self.assertEqual(result["by_category"], {})
        self.assertEqual(result["unclassified_count"], 0)

    def test_future_top_level_notes_difference_is_reported(self) -> None:
        first = manifest(notes="first release note")
        second = manifest(notes="second release note")
        result = is_reproducible_pair(first, second)
        self.assertFalse(result["reproducible"])
        self.assertTrue("top_key_differs:notes" in result["reasons"])

    def test_path_rule_prefix_and_suffix_must_both_match(self) -> None:
        base = manifest(
            {
                "pkg/a.dll": {"sha256": digest("a"), "bytes": 1},
                "pkg/a.txt": {"sha256": digest("a"), "bytes": 1},
            }
        )
        target = manifest(
            {
                "pkg/a.dll": {"sha256": digest("b"), "bytes": 1},
                "pkg/a.txt": {"sha256": digest("b"), "bytes": 1},
            }
        )
        result = diff_manifests(
            base,
            target,
            path_rules=[{"category": "dlls", "prefix": "pkg/", "suffix": ".dll"}],
        )
        self.assertEqual(result["by_category"]["dlls"]["changed"], ["pkg/a.dll"])
        self.assertEqual(result["by_category"]["unclassified"]["changed"], ["pkg/a.txt"])
        self.assertEqual(result["unclassified_count"], 1)

    def test_empty_files_are_reproducible_when_metadata_matches(self) -> None:
        first = manifest()
        second = manifest()
        result = is_reproducible_pair(first, second)
        self.assertTrue(result["reproducible"])
        self.assertTrue(result["payload_files_identical"])
        self.assertEqual(result["file_added_count"], 0)
        self.assertEqual(result["file_removed_count"], 0)
        self.assertEqual(result["file_changed_count"], 0)

    def test_canonical_result_is_copy_and_input_json_is_unchanged(self) -> None:
        original = manifest({"a": {"sha256": digest("a"), "bytes": 3, "future": {"x": 1}}})
        before = json.dumps(original, sort_keys=True)
        normalized = canonical_payload_manifest(original)
        normalized["files"]["a"]["bytes"] = 99
        after = json.dumps(original, sort_keys=True)
        self.assertEqual(before, after)
        self.assertEqual(original["files"]["a"]["bytes"], 3)


if __name__ == "__main__":
    unittest.main()
