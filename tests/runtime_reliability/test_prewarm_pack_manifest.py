"""CPU-only tests for the native prewarm pack import gate."""

import importlib.util
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from types import MappingProxyType


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/prewarm_pack_manifest.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_prewarm_pack_manifest", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class PrewarmPackManifestTests(unittest.TestCase):
    def setUp(self):
        self.current = {"driver_fingerprint": "de" * 32, "igc_fingerprint": "f4" * 32}
        self.entries = [
            {"name": "z.a770bin", "sha256": "a1" * 32, "size_bytes": 2048},
            {"name": "cache/a.a770bin", "sha256": "b2" * 32, "size_bytes": 512},
            {"name": "m.a770bin", "sha256": "c3" * 32, "size_bytes": 1024},
        ]
        self.manifest = dict(self.current, format_version=1, entries=self.entries)
        self.files = {entry["name"]: entry["sha256"] for entry in self.entries}

    def test_format_and_canonical_json(self):
        self.assertEqual(mod.FORMAT_VERSION, 1)
        self.assertIsNotNone(mod.HEX64_RE.fullmatch("a1" * 32))
        for value in ("A" * 64, "g" * 64, "a" * 63, "a" * 65, "a" * 64 + "\n"):
            with self.subTest(value=value):
                self.assertIsNone(mod.HEX64_RE.match(value))
        data = {"z": "\u96ea", "a": {"x": False, "b": [1, None]}}
        expected = b'{"a":{"b":[1,null],"x":false},"z":"\\u96ea"}'
        self.assertEqual(mod.canonical_json_bytes(data), expected)
        with self.assertRaises(TypeError):
            mod.canonical_json_bytes(object())

    def test_valid_manifest_and_zero_size(self):
        expected = {"ok": True, "errors": [], "entry_count": 3}
        self.assertEqual(mod.validate_manifest(self.manifest), expected)
        self.entries[0]["size_bytes"] = 0
        self.entries[1]["sha256"] = "B2" * 32
        self.manifest.update(driver_fingerprint="DE" * 32, igc_fingerprint="F4" * 32)
        self.assertEqual(mod.validate_manifest(self.manifest), expected)

    def test_invalid_version_and_fingerprints(self):
        for field, value, code in (
            ("format_version", 2, "unsupported_format_version"),
            ("format_version", True, "unsupported_format_version"),
            ("driver_fingerprint", "xyz", "invalid_driver_fingerprint"),
            ("igc_fingerprint", "f" * 63, "invalid_igc_fingerprint"),
            ("igc_fingerprint", "g" * 64, "invalid_igc_fingerprint"),
        ):
            with self.subTest(field=field, value=value):
                report = mod.validate_manifest({**self.manifest, field: value})
                self.assertFalse(report["ok"])
                self.assertEqual(report["errors"], [code])
                self.assertEqual(report["entry_count"], 3)

    def test_invalid_sizes_and_digests(self):
        for size in (-1, True, False, 1.5, "12", None):
            with self.subTest(size=size):
                self.entries[1]["size_bytes"] = size
                report = mod.validate_manifest(self.manifest)
                self.assertFalse(report["ok"])
                self.assertEqual(report["errors"], ["invalid_entry_size_bytes:entries[1].size_bytes"])
        self.entries[1]["size_bytes"] = 512
        for digest in ("a" * 63, "a" * 65, "g" * 64, 123, None):
            with self.subTest(digest=digest):
                self.entries[2]["sha256"] = digest
                report = mod.validate_manifest(self.manifest)
                self.assertFalse(report["ok"])
                self.assertEqual(report["errors"], ["invalid_entry_sha256:entries[2].sha256"])

    def test_invalid_entry_paths(self):
        for name in (
            "../evil.a770bin", "C:/evil.a770bin", "/tmp/a.a770bin", "wrong.bin",
            r"cache\..\evil.a770bin", r"\\server\share\x.a770bin", r".\D:evil.a770bin",
            "cache/a:stream.a770bin", "cache/.. /x.a770bin", "NUL.a770bin",
            "x.a770bin/", "x\x00.a770bin", "", None, [],
        ):
            with self.subTest(name=name):
                self.entries[0]["name"] = name
                report = mod.validate_manifest(self.manifest)
                self.assertFalse(report["ok"])
                self.assertEqual(report["errors"], ["invalid_entry_path:entries[0].name"])

    def test_duplicate_names_after_normalization(self):
        for name in ("cache/a.a770bin", r".\CACHE\A.a770bin", "cache/./a.a770bin"):
            with self.subTest(name=name):
                self.entries[2]["name"] = name
                report = mod.validate_manifest(self.manifest)
                self.assertFalse(report["ok"])
                self.assertEqual(report["errors"], ["duplicate_entry_name:entries[2].name"])

    def test_malformed_structures_and_error_order(self):
        self.assertEqual(
            mod.validate_manifest(None),
            {"ok": False, "errors": ["manifest_not_dict"], "entry_count": 0},
        )
        self.assertEqual(
            mod.validate_manifest(dict(self.manifest, entries={})),
            {"ok": False, "errors": ["entries_not_list"], "entry_count": 0},
        )
        report = mod.validate_manifest({"entries": [None, {}]})
        self.assertFalse(report["ok"])
        self.assertEqual(report["entry_count"], 2)
        self.assertEqual(report["errors"], [
            "unsupported_format_version",
            "invalid_driver_fingerprint",
            "invalid_igc_fingerprint",
            "entry_not_dict:entries[0]",
            "invalid_entry_path:entries[1].name",
            "invalid_entry_sha256:entries[1].sha256",
            "invalid_entry_size_bytes:entries[1].size_bytes",
        ])

    def test_reject_bad_arguments_and_deferred_checks(self):
        expected = {
            "ok": False,
            "action": "reject_arguments",
            "errors": ["bad_arguments"],
            "import_entries": [],
            "skipped": [],
        }
        for current, files in (
            (self.current, []),
            (None, self.files),
            ({"igc_fingerprint": "f4" * 32}, self.files),
            ({"driver_fingerprint": "de" * 32}, self.files),
        ):
            with self.subTest(current=current, files=files):
                self.assertEqual(mod.plan_cache_import(self.manifest, current, files), expected)
        plan = mod.plan_cache_import(
            self.manifest, self.current, self.files, allow_sha_check_deferred=True
        )
        self.assertEqual(plan, expected)

    def test_reject_whole_invalid_manifest(self):
        self.manifest["format_version"] = 99
        plan = mod.plan_cache_import(self.manifest, self.current, self.files)
        self.assertFalse(plan["ok"])
        self.assertEqual(plan["action"], "reject_manifest")
        self.assertEqual(plan["errors"], ["unsupported_format_version"])
        self.assertEqual(plan["import_entries"], [])
        self.assertEqual(plan["skipped"], [
            {"name": entry["name"], "reason": "manifest_invalid"} for entry in self.entries
        ])

    def test_bad_entry_blocks_otherwise_valid_files(self):
        self.entries.append(42)
        plan = mod.plan_cache_import(self.manifest, self.current, self.files)
        self.assertEqual(plan["action"], "reject_manifest")
        self.assertEqual(plan["errors"], ["entry_not_dict:entries[3]"])
        self.assertEqual(plan["import_entries"], [])
        self.assertEqual(len(plan["skipped"]), 3)
        self.assertEqual(mod.plan_cache_import([], self.current, self.files)["skipped"], [])

    def test_driver_mismatch_takes_priority(self):
        for igc in (self.current["igc_fingerprint"], "0" * 64):
            with self.subTest(igc=igc):
                current = {"driver_fingerprint": "1" * 64, "igc_fingerprint": igc}
                plan = mod.plan_cache_import(self.manifest, current, self.files)
                self.assertTrue(plan["ok"])
                self.assertEqual(plan["action"], "skip_foreign_driver_recompile_local")
                self.assertEqual(plan["errors"], [])
                self.assertEqual(plan["import_entries"], [])
                self.assertEqual(len(plan["skipped"]), 3)
                self.assertEqual([s["reason"] for s in plan["skipped"]], ["driver_mismatch"] * 3)

    def test_igc_mismatch_is_safe_fallback(self):
        current = dict(self.current, igc_fingerprint="2" * 64)
        plan = mod.plan_cache_import(self.manifest, current, self.files)
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["action"], "skip_foreign_driver_recompile_local")
        self.assertEqual(plan["import_entries"], [])
        self.assertEqual(plan["errors"], [])
        self.assertEqual(plan["skipped"], [
            {"name": entry["name"], "reason": "igc_mismatch"} for entry in self.entries
        ])

    def test_partial_import_with_missing_and_one_changed_hex_digit(self):
        del self.files["z.a770bin"]
        self.files["m.a770bin"] = "c3" * 31 + "c4"
        plan = mod.plan_cache_import(self.manifest, self.current, self.files)
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["action"], "partial_import")
        self.assertEqual(plan["errors"], [])
        self.assertEqual(plan["import_entries"], [self.entries[1]])
        self.assertEqual(plan["skipped"], [
            {"name": "z.a770bin", "reason": "missing_file"},
            {"name": "m.a770bin", "reason": "sha256_mismatch"},
        ])

    def test_all_matched_sorted_copies_and_case_insensitive_lookup(self):
        self.current.update(driver_fingerprint="DE" * 32, igc_fingerprint="F4" * 32)
        self.entries[1].update(name=r".\Cache\A.a770bin", sha256="B2" * 32)
        files = MappingProxyType({
            "./Z.a770bin": "A1" * 32,
            "cache/a.a770bin": "b2" * 32,
            r".\M.a770bin": "C3" * 32,
        })
        plan = mod.plan_cache_import(self.manifest, self.current, files)
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["action"], "import_matched")
        self.assertEqual(plan["errors"], [])
        self.assertEqual(plan["skipped"], [])
        expected = [self.entries[1], self.entries[2], self.entries[0]]
        self.assertEqual(plan["import_entries"], expected)
        for copied, original in zip(plan["import_entries"], expected):
            self.assertIsNot(copied, original)

    def test_all_hashes_wrong_or_only_sizes_provided(self):
        for value in ("0" * 64, 2048):
            with self.subTest(value=value):
                files = dict.fromkeys(self.files, value)
                plan = mod.plan_cache_import(self.manifest, self.current, files)
                self.assertFalse(plan["ok"])
                self.assertEqual(plan["action"], "no_valid_entries")
                self.assertEqual(plan["import_entries"], [])
                self.assertEqual(plan["errors"], [])
                self.assertEqual([s["reason"] for s in plan["skipped"]], ["sha256_mismatch"] * 3)

    def test_missing_files_and_empty_pack(self):
        plan = mod.plan_cache_import(self.manifest, self.current, {})
        self.assertFalse(plan["ok"])
        self.assertEqual(plan["action"], "no_valid_entries")
        self.assertEqual([s["reason"] for s in plan["skipped"]], ["missing_file"] * 3)
        empty = mod.plan_cache_import(dict(self.manifest, entries=[]), self.current, {})
        self.assertFalse(empty["ok"])
        self.assertEqual(empty["action"], "no_valid_entries")
        self.assertEqual(empty["skipped"], [])

    def test_conflicting_aliases_and_unsafe_scan_keys(self):
        files = {
            "../z.a770bin": "a1" * 32,
            "/z.a770bin": "a1" * 32,
            "cache/a.a770bin": "b2" * 32,
            r".\CACHE\a.a770bin": "0" * 64,
            "m.a770bin": "c3" * 32,
        }
        plan = mod.plan_cache_import(self.manifest, self.current, files)
        self.assertEqual(plan["import_entries"], [self.entries[2]])
        self.assertEqual(plan["skipped"], [
            {"name": "z.a770bin", "reason": "missing_file"},
            {"name": "cache/a.a770bin", "reason": "sha256_mismatch"},
        ])
        reversed_files = dict(reversed(files.items()))
        self.assertEqual(plan, mod.plan_cache_import(self.manifest, self.current, reversed_files))

    def test_inputs_unchanged_and_result_independent_of_key_order(self):
        self.current["driver_fingerprint"] = "DE" * 32
        self.files[r".\Cache\a.a770bin"] = self.files.pop("cache/a.a770bin").upper()
        before = deepcopy((self.manifest, self.current, self.files))
        first = mod.plan_cache_import(self.manifest, self.current, self.files)
        self.assertEqual(self.manifest, before[0])
        self.assertEqual(self.current, before[1])
        self.assertEqual(self.files, before[2])
        second = mod.plan_cache_import(
            dict(reversed(self.manifest.items())),
            dict(reversed(self.current.items())),
            dict(reversed(self.files.items())),
        )
        self.assertEqual(first["action"], "import_matched")
        self.assertEqual(first, second)

    def test_mixed_case_fingerprints_and_sha256(self):
        self.manifest.update(driver_fingerprint="dE" * 32, igc_fingerprint="Af09" * 16)
        self.current.update(driver_fingerprint="De" * 32, igc_fingerprint="aF09" * 16)
        self.entries[0]["sha256"] = "aBcD0123" * 8
        self.files["z.a770bin"] = "AbCd0123" * 8
        self.assertTrue(mod.validate_manifest(self.manifest)["ok"])
        plan = mod.plan_cache_import(self.manifest, self.current, self.files)
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["action"], "import_matched")
        expected = [self.entries[1], self.entries[2], self.entries[0]]
        self.assertEqual(plan["import_entries"], expected)
        self.assertEqual(plan["import_entries"][-1]["sha256"], "aBcD0123" * 8)
        self.assertEqual(plan["skipped"], [])

    def test_available_files_backslash_keys(self):
        entry = dict(self.entries[1], name="cache/kernels/fast.a770bin")
        manifest = dict(self.manifest, entries=[entry])
        files = {r"cache\kernels\fast.a770bin": entry["sha256"]}
        plan = mod.plan_cache_import(manifest, self.current, files)
        self.assertEqual(plan["action"], "import_matched")
        self.assertEqual(plan["import_entries"], [entry])
        self.assertEqual(plan["skipped"], [])

        unsafe = {r"cache\..\cache\kernels\fast.a770bin": entry["sha256"]}
        rejected = mod.plan_cache_import(manifest, self.current, unsafe)
        self.assertEqual(rejected["import_entries"], [])
        self.assertEqual(
            rejected["skipped"], [{"name": entry["name"], "reason": "missing_file"}]
        )

    def test_dot_prefix_normalization_is_consistent(self):
        original = self.entries[1]
        for declared, scanned in (("./", ""), ("", "./"), ("././", "./")):
            with self.subTest(declared=declared, scanned=scanned):
                entry = dict(original, name=declared + original["name"])
                manifest = dict(self.manifest, entries=[entry])
                files = {scanned + original["name"]: original["sha256"]}
                plan = mod.plan_cache_import(manifest, self.current, files)
                self.assertEqual(plan["action"], "import_matched")
                self.assertEqual(plan["import_entries"], [entry])
                self.assertEqual(plan["skipped"], [])

        alias = dict(original, name="././cache/a.a770bin")
        duplicate = dict(self.manifest, entries=[original, alias])
        self.assertEqual(
            mod.validate_manifest(duplicate)["errors"], ["duplicate_entry_name:entries[1].name"]
        )
        escape = dict(original, name="./../cache/a.a770bin")
        invalid = dict(self.manifest, entries=[escape])
        self.assertEqual(
            mod.validate_manifest(invalid)["errors"], ["invalid_entry_path:entries[0].name"]
        )
        hidden = dict(original, name="./.cache/a.a770bin")
        plan = mod.plan_cache_import(dict(self.manifest, entries=[hidden]), self.current, self.files)
        self.assertEqual(plan["skipped"], [{"name": hidden["name"], "reason": "missing_file"}])

    def test_empty_entries_validate_but_never_import(self):
        manifest = dict(self.manifest, entries=[])
        self.assertEqual(
            mod.validate_manifest(manifest), {"ok": True, "errors": [], "entry_count": 0}
        )
        expected = {
            "ok": False,
            "action": "no_valid_entries",
            "errors": [],
            "import_entries": [],
            "skipped": [],
        }
        self.assertEqual(mod.plan_cache_import(manifest, self.current, self.files), expected)
        foreign = dict(self.current, driver_fingerprint="0" * 64)
        self.assertEqual(
            mod.plan_cache_import(manifest, foreign, self.files),
            dict(expected, ok=True, action="skip_foreign_driver_recompile_local"),
        )

    def test_validate_10000_entries_under_1_5_seconds(self):
        entries = [
            {"name": f"cache/kernel_{i:05d}.a770bin", "sha256": f"{i:064x}", "size_bytes": i}
            for i in range(10_000)
        ]
        manifest = dict(self.manifest, entries=entries)
        start = perf_counter()
        report = mod.validate_manifest(manifest)
        elapsed = perf_counter() - start
        self.assertEqual(report, {"ok": True, "errors": [], "entry_count": 10_000})
        self.assertLess(elapsed, 1.5, f"Validating 10,000 entries took {elapsed:.3f}s")

        entries[-1]["name"] = r".\CACHE\kernel_00000.a770bin"
        self.assertEqual(
            mod.validate_manifest(manifest)["errors"], ["duplicate_entry_name:entries[9999].name"]
        )


if __name__ == "__main__":
    unittest.main()
