"""CPU-only contract tests for ROADMAP P0.8, without loading cuda_a770."""

from copy import deepcopy
import importlib.util
from pathlib import Path
import random
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "python/cuda_a770/_cache_fingerprint.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_cache_fingerprint", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class FingerprintTests(unittest.TestCase):
    def setUp(self):
        self.versions = {"driver_version": "32.0.101.1", "igc_version": "2.5"}
        self.fp = mod.build_fingerprint(**self.versions, ptx_target_sm=86)

    def test_default_format_and_sm_spellings(self):
        self.assertEqual(mod.CACHE_FORMAT_VERSION, 2)
        self.assertEqual(
            self.fp,
            dict(self.versions, ptx_target_sm=86, cache_format=2, oneapi_sdk="", extra={}),
        )
        for target in ("sm_86", "86", 86):
            with self.subTest(target=target):
                fp = mod.build_fingerprint(**self.versions, ptx_target_sm=target)
                self.assertIs(type(fp["ptx_target_sm"]), int)
                self.assertEqual(fp, self.fp)
                self.assertEqual(mod.fingerprint_digest(fp), mod.fingerprint_digest(self.fp))
        for target in ("sm_80", "80", 80):
            fp = mod.build_fingerprint(**self.versions, ptx_target_sm=target, cache_format=1)
            self.assertEqual(fp["ptx_target_sm"], 80)
            self.assertEqual(fp["cache_format"], 1)

    def test_extra_is_a_deep_snapshot(self):
        extra = {"options": [{"flags": ["-O2"]}]}
        fp = mod.build_fingerprint(**self.versions, ptx_target_sm=86, extra=extra)
        digest = mod.fingerprint_digest(fp)
        extra["options"][0]["flags"].append("-g")
        extra["tag"] = "late"
        self.assertEqual(fp["extra"], {"options": [{"flags": ["-O2"]}]})
        self.assertEqual(mod.fingerprint_digest(fp), digest)
        self.assertEqual(self.fp["extra"], {})

    def test_invalid_versions_and_targets(self):
        for name in ("driver_version", "igc_version"):
            for value in ("", " \t\n", None, 101):
                with self.subTest(field=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        mod.build_fingerprint(**{**self.versions, name: value}, ptx_target_sm=86)
        for target in ("", "sm_", "sm_8x", "86.0", "compute_86", "-1", 0, -86, 86.0, True, None):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "ptx_target_sm"):
                mod.build_fingerprint(**self.versions, ptx_target_sm=target)

    def test_extra_requires_json_serializable_dict(self):
        circular = {}
        circular["self"] = circular
        for extra in ([], {"bad": [object()]}, {"set": {1}}, circular):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "extra"):
                mod.build_fingerprint(**self.versions, ptx_target_sm=86, extra=extra)

    def test_digest_canonical_json_and_field_sensitivity(self):
        fp = mod.build_fingerprint(
            **self.versions,
            ptx_target_sm=86,
            oneapi_sdk="2026.0",
            extra={"mode": "fast", "flags": ["\u03b1", 1]},
        )
        digest = mod.fingerprint_digest(fp)
        # Fixed SHA-256 vector includes a non-ASCII character and nested keys.
        self.assertEqual(digest, "bfc95e2db1c59afb44e227f02c4f8934a9abfc267b988ce438f20fbab0e2e23b")
        self.assertRegex(digest, r"^[0-9a-f]{64}$")
        reordered = dict(reversed(fp.items()))
        reordered["extra"] = dict(reversed(fp["extra"].items()))
        self.assertEqual(mod.fingerprint_digest(reordered), digest)
        for name, value in (
            ("driver_version", "32.0.101.2"),
            ("igc_version", "2.6"),
            ("ptx_target_sm", 80),
            ("cache_format", 1),
            ("oneapi_sdk", "2025.0"),
            ("extra", {}),
        ):
            with self.subTest(field=name):
                self.assertNotEqual(mod.fingerprint_digest({**fp, name: value}), digest)

    def test_compatibility_normalizes_sm_and_checks_only_binding_fields(self):
        check = mod.is_cache_entry_compatible
        self.assertEqual(check(self.fp, self.fp), (True, "exact_match"))
        entry = {**self.versions, "ptx_target_sm": "sm_86", "cache_format": 2}
        self.assertEqual(check(entry, self.fp), (True, "exact_match"))
        current = dict(self.fp, ptx_target_sm="86", oneapi_sdk="2026.0", extra={"opt": 3})
        self.assertEqual(check(entry, current), (True, "exact_match"))
        for wrong_type in ("2", 2.0):
            self.assertEqual(
                check(dict(entry, cache_format=wrong_type), self.fp),
                (False, "cache_format_mismatch"),
            )

    def test_missing_binding_fields_require_explicit_opt_in(self):
        check = mod.is_cache_entry_compatible
        for field in ("driver_version", "igc_version", "ptx_target_sm", "cache_format"):
            partial = self.fp.copy()
            del partial[field]
            with self.subTest(field=field):
                self.assertEqual(check(partial, self.fp), (False, "missing_fingerprint"))
                self.assertEqual(
                    check(partial, self.fp, allow_missing=True), (True, "legacy_allowed")
                )
        self.assertEqual(check(None, self.fp, allow_missing=False), (False, "missing_fingerprint"))
        self.assertEqual(check(None, self.fp, allow_missing=True), (True, "legacy_allowed"))
        with self.assertRaisesRegex(ValueError, "current_fp"):
            check(None, {}, allow_missing=True)

    def test_mismatch_priority_driver_igc_format_sm(self):
        check = mod.is_cache_entry_compatible
        entry = dict(self.fp, driver_version="old", ptx_target_sm="sm_80")
        self.assertEqual(check(entry, self.fp), (False, "driver_version_mismatch"))
        entry.update(igc_version="old", cache_format=1)
        self.assertEqual(
            check(entry, self.fp, allow_missing=True), (False, "driver_version_mismatch")
        )
        entry["driver_version"] = self.fp["driver_version"]
        self.assertEqual(check(entry, self.fp), (False, "igc_version_mismatch"))
        entry["igc_version"] = self.fp["igc_version"]
        self.assertEqual(check(entry, self.fp), (False, "cache_format_mismatch"))
        entry["cache_format"] = 2
        self.assertEqual(check(entry, self.fp), (False, "target_sm_mismatch"))

    def test_unknown_fingerprint_metadata_preserves_core_comparison(self):
        entry = dict(self.fp, build_info={"flags": ["-O2"]}, producer="compiler-a")
        current = dict(self.fp, producer="compiler-b", build_id=17)
        self.assertNotEqual(mod.fingerprint_digest(entry), mod.fingerprint_digest(current))
        self.assertEqual(mod.is_cache_entry_compatible(entry, current), (True, "exact_match"))
        self.assertEqual(mod.is_cache_entry_compatible(current, entry), (True, "exact_match"))
        entry["igc_version"] = "2.4"
        self.assertEqual(
            mod.is_cache_entry_compatible(entry, current), (False, "igc_version_mismatch")
        )


class EvictionTests(unittest.TestCase):
    def setUp(self):
        self.fp = mod.build_fingerprint(
            driver_version="32.0.101.1", igc_version="2.5", ptx_target_sm=86
        )
        self.old = dict(self.fp, driver_version="31.0")

    def entry(self, key, size, access, **overrides):
        return {"key": key, "size_bytes": size, "last_access": access, "fp": self.fp, **overrides}

    def plan(self, entries, max_bytes, **options):
        return mod.plan_cache_eviction(
            entries, current_fp=self.fp, max_total_bytes=max_bytes, **options
        )

    def test_ten_entries_byte_and_count_limits(self):
        entries = [
            self.entry(f"k{i}", 10 * (i + 1), i + 0.5)
            for i in (7, 0, 4, 1, 9, 3, 6, 5, 8, 2)
        ]
        before = deepcopy(entries)
        # Start with 550 bytes. Removing 10 + 20 + 30 + 40 reaches 450.
        by_size = self.plan(entries, 450, max_entries=8)
        self.assertEqual(by_size["evict_keys"], ["k0", "k1", "k2", "k3"])
        self.assertEqual(
            by_size["evict_reasons"], dict.fromkeys(["k0", "k1", "k2", "k3"], "capacity")
        )
        self.assertEqual(by_size["kept_keys"], ["k7", "k4", "k9", "k6", "k5", "k8"])
        self.assertEqual(by_size["projected_bytes"], 450)
        self.assertEqual(by_size["projected_count"], 6)
        self.assertEqual(by_size["unreclaimable_bytes"], 0)
        self.assertEqual(by_size["unreclaimable_count"], 0)
        by_count = self.plan(entries, 1000, max_entries=4)
        self.assertEqual(by_count["evict_keys"], ["k0", "k1", "k2", "k3", "k4", "k5"])
        self.assertEqual(by_count["kept_keys"], ["k7", "k9", "k6", "k8"])
        self.assertEqual(by_count["projected_bytes"], 340)
        self.assertEqual(by_count["projected_count"], 4)
        self.assertEqual(entries, before)

    def test_high_water_is_only_a_trigger(self):
        for total in (85, 86, 100):
            with self.subTest(total=total):
                plan = self.plan([self.entry("a", 1, 0), self.entry("b", total - 1, 1)], 100)
                self.assertEqual(plan["evict_keys"], [])
                self.assertEqual(plan["projected_bytes"], total)
                self.assertEqual(plan["projected_count"], 2)
        entries = [self.entry("a", 1, 0), self.entry("b", 100, 1)]
        plan = self.plan(entries, 100, high_water_ratio=0.5)
        self.assertEqual(plan["evict_keys"], ["a"])
        self.assertEqual(plan["projected_bytes"], 100)

    def test_default_limit_evicts_only_the_oldest_of_257_entries(self):
        entries = [self.entry(f"k{i}", 2, i) for i in range(256, -1, -1)]
        plan = self.plan(entries, 1024)
        self.assertEqual(plan["evict_keys"], ["k0"])
        self.assertEqual(plan["evict_reasons"], {"k0": "capacity"})
        self.assertEqual(plan["projected_count"], 256)
        self.assertEqual(plan["projected_bytes"], 512)
        self.assertEqual(self.plan(entries[:-1], 1024)["evict_keys"], [])

    def test_incompatible_first_then_capacity_with_stable_lru_ties(self):
        legacy = self.entry("legacy", 120, 8)
        del legacy["fp"]
        entries = [
            self.entry("changed", 90, 9, fp=self.old),
            self.entry("z", 10, 1),
            self.entry("a", 10, 1),
            legacy,
            self.entry("recent", 80, 2),
        ]
        plan = self.plan(entries, 80, now=0.0)
        self.assertEqual(plan["evict_keys"], ["legacy", "changed", "a", "z"])
        self.assertEqual(
            plan["evict_reasons"],
            {"legacy": "incompatible", "changed": "incompatible", "z": "capacity", "a": "capacity"},
        )
        self.assertEqual(plan["kept_keys"], ["recent"])
        self.assertEqual(plan["projected_bytes"], 80)
        self.assertEqual(plan["projected_count"], 1)
        self.assertEqual(plan["now"], 0.0)
        later = self.plan(entries, 80, now=1000.0)
        self.assertEqual(later, dict(plan, now=1000.0))
        # The two stale removals alone are enough for a 100-byte budget.
        self.assertEqual(self.plan(entries, 100)["evict_keys"], ["legacy", "changed"])

    def test_mixed_pins_survive_both_removal_phases(self):
        entries = [
            self.entry("in-use", 60, 0, pinned=True),
            self.entry("stale-pinned", 75, 1, fp=self.old, pinned=True),
            self.entry("idle", 30, 2),
            self.entry("stale", 10, 3, fp=self.old),
        ]
        plan = self.plan(entries, 100, max_entries=1)
        self.assertEqual(plan["evict_keys"], ["stale", "idle"])
        self.assertEqual(plan["evict_reasons"], {"stale": "incompatible", "idle": "capacity"})
        self.assertNotIn("in-use", plan["evict_keys"])
        self.assertNotIn("stale-pinned", plan["evict_keys"])
        self.assertEqual(plan["retained_incompatible_keys"], ["stale-pinned"])
        self.assertEqual(plan["kept_keys"], ["in-use", "stale-pinned"])
        self.assertEqual(plan["projected_bytes"], 135)
        self.assertEqual(plan["projected_count"], 2)
        self.assertEqual(plan["unreclaimable_bytes"], 35)
        self.assertEqual(plan["unreclaimable_count"], 1)

    def test_all_pinned_over_both_limits(self):
        entries = [
            self.entry("mapped", 120, 1, pinned=True),
            self.entry("legacy", 90, 0, pinned=True, fp=None),
            self.entry("old", 40, 2, pinned=True, fp=self.old),
        ]
        plan = self.plan(entries, 64, max_entries=1)
        self.assertEqual(plan["evict_keys"], [])
        self.assertEqual(plan["evict_reasons"], {})
        self.assertEqual(plan["kept_keys"], ["mapped", "legacy", "old"])
        self.assertEqual(plan["retained_incompatible_keys"], ["legacy", "old"])
        self.assertEqual(plan["projected_bytes"], 250)
        self.assertEqual(plan["projected_count"], 3)
        self.assertEqual(plan["unreclaimable_bytes"], 186)
        self.assertEqual(plan["unreclaimable_count"], 2)

    def test_duplicate_keys_count_once_and_any_pin_protects_the_file(self):
        entries = [
            self.entry("shared", 25, 0, fp=self.old),
            self.entry("victim", 20, 1),
            self.entry("shared", 30, 2, pinned=True),
            self.entry("victim", 20, 1),
        ]
        plan = self.plan(entries, 30)
        self.assertEqual(plan["evict_keys"], ["victim"])
        self.assertEqual(plan["kept_keys"], ["shared"])
        self.assertEqual(plan["retained_incompatible_keys"], ["shared"])
        self.assertEqual(plan["projected_bytes"], 30)
        self.assertEqual(plan["projected_count"], 1)

    def test_latest_access_wins_for_duplicate_keys(self):
        entries = [
            self.entry("reused", 40, 9),
            self.entry("other", 10, 5),
            self.entry("reused", 20, 1),
        ]
        plan = self.plan(entries, 40)
        self.assertEqual(plan["evict_keys"], ["other"])
        self.assertEqual(plan["kept_keys"], ["reused"])
        self.assertEqual(plan["projected_bytes"], 40)

    def test_empty_and_zero_limits(self):
        empty = self.plan([], 0, max_entries=0)
        self.assertEqual(empty["evict_keys"], [])
        self.assertEqual(empty["kept_keys"], [])
        self.assertEqual(empty["projected_bytes"], 0)
        self.assertEqual(empty["projected_count"], 0)
        plan = self.plan([self.entry("zero", 0, 1), self.entry("one", 1, 2)], 0, max_entries=0)
        self.assertEqual(plan["evict_keys"], ["zero", "one"])
        self.assertEqual(plan["unreclaimable_bytes"], 0)
        self.assertEqual(plan["unreclaimable_count"], 0)

    def test_invalid_limits_and_records_fail_explicitly(self):
        with self.assertRaisesRegex(ValueError, "max_total_bytes"):
            self.plan([], -1)
        with self.assertRaisesRegex(ValueError, "max_entries"):
            self.plan([], 100, max_entries=-1)
        for ratio in (-0.5, 1.5, float("nan")):
            with self.subTest(ratio=ratio), self.assertRaisesRegex(ValueError, "high_water_ratio"):
                self.plan([], 100, high_water_ratio=ratio)
        with self.assertRaisesRegex(ValueError, "size_bytes"):
            self.plan([self.entry("bad", -5, 2)], 100)
        with self.assertRaisesRegex(ValueError, "last_access"):
            self.plan([self.entry("bad", 5, float("inf"))], 100)
        with self.assertRaisesRegex(TypeError, "pinned"):
            self.plan([self.entry("bad", 5, 2, pinned="false")], 100)

    def test_lru_ties_use_lexicographic_keys_in_both_phases(self):
        entries = [
            self.entry("z", 10, 1),
            self.entry("old-2", 10, 7, fp=self.old),
            self.entry("m", 10, 1),
            self.entry("old-10", 10, 7, fp=self.old),
            self.entry("a", 10, 1),
        ]
        for rows in (entries, entries[::-1], entries[2:] + entries[:2]):
            with self.subTest(order=[row["key"] for row in rows]):
                plan = self.plan(rows, 10)
                self.assertEqual(plan["evict_keys"], ["old-10", "old-2", "a", "m"])
                self.assertEqual(plan["kept_keys"], ["z"])
                self.assertEqual(plan["projected_bytes"], 10)
                self.assertEqual(plan["projected_count"], 1)

    def test_zero_byte_and_count_limits_are_independent(self):
        entries = [self.entry("payload", 12, 1), self.entry("empty", 0, 2)]
        by_size = self.plan(entries, 0, max_entries=2)
        self.assertEqual(by_size["evict_keys"], ["payload"])
        self.assertEqual(by_size["kept_keys"], ["empty"])
        self.assertEqual(by_size["projected_bytes"], 0)
        self.assertEqual(by_size["projected_count"], 1)
        by_count = self.plan(entries, 12, max_entries=0)
        self.assertEqual(by_count["evict_keys"], ["payload", "empty"])
        self.assertEqual(by_count["projected_count"], 0)
        self.assertEqual(by_count["projected_bytes"], 0)
        entries.append(self.entry("mapped", 7, 0, pinned=True, fp=self.old))
        both = self.plan(entries, 0, max_entries=0)
        self.assertEqual(both["evict_keys"], ["payload", "empty"])
        self.assertEqual(both["retained_incompatible_keys"], ["mapped"])
        self.assertEqual(both["unreclaimable_bytes"], 7)
        self.assertEqual(both["unreclaimable_count"], 1)

    def test_eviction_leaves_list_and_nested_metadata_unchanged(self):
        shared = dict(self.fp, ptx_target_sm="sm_86", extra={"flags": ["-O2"]})
        entries = [
            self.entry("keep", 3, 9, fp=shared),
            self.entry("stale", 5, 7, fp=self.old),
            self.entry("evict", 2, 1, fp=shared),
            self.entry("keep", 1, 0, pinned=True, fp=shared),
        ]
        before = deepcopy(entries)
        current_before = deepcopy(self.fp)
        plan = self.plan(entries, 3, now=42)
        self.assertEqual(plan["evict_keys"], ["stale", "evict"])
        self.assertEqual(entries, before)
        self.assertEqual(self.fp, current_before)
        self.assertIs(entries[0]["fp"], shared)
        self.assertIs(entries[2]["fp"], shared)
        self.assertIs(entries[3]["fp"], shared)

    def test_seeded_mixed_eviction_invariants(self):
        rng = random.Random(770)
        entries = [
            self.entry(
                f"k{i}", rng.randint(1, 64), rng.randrange(6),
                pinned=rng.random() < 0.25, fp=self.old if rng.random() < 0.4 else self.fp,
            )
            for i in range(50)
        ]
        rng.shuffle(entries)
        rows = {row["key"]: row for row in entries}
        pinned = {k for k, row in rows.items() if row["pinned"]}
        stale = {k for k, row in rows.items() if row["fp"] == self.old}
        self.assertTrue(pinned & stale)
        self.assertTrue(pinned - stale)
        self.assertTrue(stale - pinned)
        self.assertTrue(rows.keys() - pinned - stale)

        def size(keys):
            return sum(rows[k]["size_bytes"] for k in keys)

        order = sorted(rows, key=lambda k: (rows[k]["last_access"], k))
        incompatible = [k for k in order if k in stale and k not in pinned]
        eligible = [k for k in order if k not in pinned and k not in stale]
        for budget, limit in ((4096, 50), (700, 50), (4096, 18), (0, 0)):
            with self.subTest(max_total_bytes=budget, max_entries=limit):
                plan = self.plan(entries, budget, max_entries=limit)
                evicted, kept = plan["evict_keys"], plan["kept_keys"]
                self.assertCountEqual(evicted + kept, rows.keys())
                self.assertTrue(pinned.isdisjoint(evicted))
                self.assertCountEqual(plan["retained_incompatible_keys"], pinned & stale)
                capacity = evicted[len(incompatible):]
                self.assertEqual(evicted, incompatible + eligible[:len(capacity)])
                self.assertEqual(
                    plan["evict_reasons"],
                    {k: "incompatible" if k in stale else "capacity" for k in evicted},
                )
                self.assertEqual(plan["projected_bytes"], size(kept))
                self.assertEqual(plan["projected_count"], len(kept))
                self.assertEqual(plan["unreclaimable_bytes"], max(0, size(pinned) - budget))
                self.assertEqual(plan["unreclaimable_count"], max(0, len(pinned) - limit))
                self.assertLessEqual(size(kept), max(budget, size(pinned)))
                self.assertLessEqual(len(kept), max(limit, len(pinned)))
                if capacity:
                    # Restoring the last LRU victim must violate at least one limit.
                    self.assertTrue(size(kept + capacity[-1:]) > budget or len(kept) + 1 > limit)


if __name__ == "__main__":
    unittest.main()
