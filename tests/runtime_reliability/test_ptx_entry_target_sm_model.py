"""CPU-only selection, metadata and attribute checks for the P1.3b oracle."""

import unittest
from itertools import product

from tools.module_target_sm_policy import ModuleTargetPolicy
from tools.ptx_entry_target_sm_model import (
    SUPPORTED_TARGET_SM,
    design_schema_version,
    function_attribute_read,
    parse_ptx_metadata,
    resolve_module_target,
    select_ptx_entry,
)


def entry(arch, version, name):
    return {"arch": arch, "ptx_ver": version, "id": name}


class SelectionTests(unittest.TestCase):
    def test_empty_and_minimum_target(self):
        self.assertIsNone(select_ptx_entry([], 30))
        self.assertEqual(select_ptx_entry([entry(30, 0, 1)], 30)["match_kind"], "exact")

    def test_exact_prefers_version_and_returns_independent_copy(self):
        winner = dict(entry(86, 85, "chosen"), data={"lines": [1]})
        entries = [entry(86, 80, "old"), winner, entry(87, 90, "new")]
        result = select_ptx_entry(entries, 86)
        self.assertEqual(result, {
            "entry": winner, "selected_arch": 86, "requested_target_sm": 86,
            "is_exact": True, "match_kind": "exact",
        })
        result["entry"]["data"]["lines"].append(2)
        self.assertEqual(winner["data"]["lines"], [1])

    def test_below_beats_closer_above_and_ranks_arch_before_version(self):
        entries = [entry(87, 90, 1), entry(70, 90, 2), entry(80, 76, 3), entry(80, 80, 4)]
        result = select_ptx_entry(entries, 86)
        self.assertEqual(result, {
            "entry": entries[3], "selected_arch": 80, "requested_target_sm": 86,
            "is_exact": False, "match_kind": "below",
        })

    def test_above_chooses_lowest_arch_then_highest_version(self):
        entries = [entry(0, 99, 1), entry(90, 90, 2), entry(89, 80, 3), entry(89, 85, 4)]
        result = select_ptx_entry(entries, 87)
        self.assertEqual(result["entry"], entries[3])
        self.assertEqual(result["match_kind"], "above")

    def test_all_unknown_arch_is_arch0_even_when_versions_are_zero(self):
        entries = [entry(0, 0, "first"), entry(0, 80, "second")]
        for count in (1, 2):
            result = select_ptx_entry(entries[:count], 86)
            self.assertEqual(result["match_kind"], "arch0")
            self.assertEqual(result["entry"], entries[count - 1])
            self.assertFalse(result["is_exact"])

    def test_equal_scores_keep_input_order_in_all_buckets(self):
        for arch in (0, 75, 86, 89):
            for ids in (("z", "a"), ("a", "z")):
                with self.subTest(arch=arch, ids=ids):
                    entries = [entry(arch, 75, name) for name in ids]
                    self.assertEqual(select_ptx_entry(entries, 86)["entry"]["id"], ids[0])

    def test_small_ordered_inputs_against_independent_sort(self):
        # Put unknowns last, then prefer architectures at or below the target.
        # Distance zero makes an exact match win inside the preferred group.
        def cost(item):
            arch = item["arch"]
            return arch == 0, arch > 86, abs(arch - 86), -item["ptx_ver"]

        pairs = list(product((0, 61, 80, 86, 87, 90), (0, 85)))
        for rows in product(pairs, repeat=3):
            entries = [entry(arch, ver, i) for i, (arch, ver) in enumerate(rows)]
            self.assertEqual(select_ptx_entry(entries, 86)["entry"], min(entries, key=cost))

    def test_invalid_target_even_with_no_entries(self):
        for target in (None, True, False, 29, 86.0, "86"):
            with self.subTest(target=target), self.assertRaises(ValueError):
                select_ptx_entry([], target)

    def test_invalid_entries_even_after_exact_match(self):
        for field in ("arch", "ptx_ver"):
            for value in (-1, True, False, 0.0, "80", None):
                bad = entry(0, 0, "bad")
                bad[field] = value
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    select_ptx_entry([entry(86, 85, 1), bad], 86)
        for entries in (None, {}, [None], [{}], [{"arch": 80}], [{"ptx_ver": 80}]):
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                select_ptx_entry(entries, 86)


class MetadataTests(unittest.TestCase):
    def test_first_directives_and_extra_target_options(self):
        text = "\ufeff.version\t8.5\r\n  .target sm_80,debug, sm_87\n.version 9.0\n.target sm_90"
        self.assertEqual(parse_ptx_metadata(text), {
            "ptx_version": 85, "version_text": "8.5", "target_arch": 80, "target_text": "sm_80",
        })

    def test_comments_strings_and_numeric_spelling(self):
        text = ('// .version 7.5\n/* .target sm_61\n.version 8.1 */\n'
                '.file 1 "fake .target sm_75 // .version 6.4"\n'
                '.version /* major */ 10.02\n.target\tsm_100\0')
        self.assertEqual(parse_ptx_metadata(text), {
            "ptx_version": 102, "version_text": "10.02",
            "target_arch": 100, "target_text": "sm_100",
        })

    def test_missing_and_malformed_directives(self):
        missing = dict.fromkeys(("ptx_version", "version_text", "target_arch", "target_text"))
        for text in ("", ".entry foo()", ".version 8\n.target sm_", ".version 8.5x\n.target sm_90a"):
            with self.subTest(text=text):
                self.assertEqual(parse_ptx_metadata(text), missing)
        self.assertEqual(parse_ptx_metadata(".target sm_86"),
                         dict(missing, target_arch=86, target_text="sm_86"))
        self.assertEqual(parse_ptx_metadata(".version 7.4"),
                         dict(missing, ptx_version=74, version_text="7.4"))

    def test_target_never_searches_later_operands_or_lines(self):
        for text in (".target compute_80,sm_86", ".target\nsm_86", ".target debug\n.target sm_86"):
            with self.subTest(text=text):
                self.assertIsNone(parse_ptx_metadata(text)["target_arch"])

    def test_requires_text(self):
        for invalid in (None, b".version 8.0", 80):
            with self.assertRaises(ValueError):
                parse_ptx_metadata(invalid)


class ResolutionTests(unittest.TestCase):
    def test_schema_and_supported_targets(self):
        self.assertEqual(design_schema_version(), "p13b-v1")
        self.assertEqual(SUPPORTED_TARGET_SM, (61, 70, 75, 80, 86, 87, 89, 90))
        for sm in SUPPORTED_TARGET_SM:
            self.assertEqual(resolve_module_target(explicit_target_sm=sm)["selected_target_sm"], sm)

    def test_no_hidden_rules_or_library_inferred_profiles(self):
        expected = {"selected_target_sm": 86, "source": "legacy_fallback",
                    "device_cc_sm": 86, "matched_rule_id": None}
        self.assertEqual(resolve_module_target(), expected)
        for rules in (None, []):
            for library in ("blender.exe", "llama-cli.exe", "ggml-cuda.dll"):
                self.assertEqual(resolve_module_target(rules=rules, module_library=library), expected)

    def test_legacy_profile_over_device_only_at_fallback(self):
        for profile in (87, 61, None):
            result = resolve_module_target(legacy_auto_profile_sm=profile, device_cc_sm=80)
            self.assertEqual(result, {"source": "legacy_fallback", "device_cc_sm": 80,
                                      "selected_target_sm": profile or 80, "matched_rule_id": None})
        result = resolve_module_target(default_policy_target_sm=70, legacy_auto_profile_sm=87)
        self.assertEqual((result["selected_target_sm"], result["source"]), (70, "policy_default"))

    def test_priority_matrix_matches_existing_policy_except_legacy_fallback(self):
        cases = product((None, 90), (None, 89), (None, 87), (False, True), (None, 75))
        for explicit, user, tls, enabled, default in cases:
            rules = [{"id": "first", "target_sm": 70, "enabled": enabled}]
            expected = ModuleTargetPolicy(rules, default).resolve(
                module_library="", module_hash="ab", explicit_target_sm=explicit,
                user_env_target_sm=user, tls_stack_target=tls)
            if expected["source"] == "device_cc_fallback":
                expected.update(source="legacy_fallback", selected_target_sm=61)
            result = resolve_module_target(
                explicit_target_sm=explicit, user_env_target_sm=user, tls_target_sm=tls,
                rules=rules, module_sha256="ab", default_policy_target_sm=default,
                legacy_auto_profile_sm=61)
            with self.subTest(inputs=(explicit, user, tls, enabled, default)):
                self.assertEqual(result, expected)

    def test_enabled_first_match_and_case_insensitive_conjunction(self):
        rules = [
            {"id": "off", "target_sm": 61, "enabled": False},
            {"id": "wrong_lib", "target_sm": 70, "match_library": "other"},
            {"id": "not_prefix", "target_sm": 75, "module_sha256_prefix": "bc"},
            {"id": "both", "target_sm": 80, "match_library": "GgML", "module_sha256_prefix": "aB"},
            {"id": "later", "target_sm": 90},
        ]
        result = resolve_module_target(rules=rules, module_library="libGGml.dll", module_sha256="AbCD")
        self.assertEqual(result, {"selected_target_sm": 80, "source": "module_rule:both",
                                  "device_cc_sm": 86, "matched_rule_id": "both"})

    def test_rejects_every_bad_candidate_even_if_shadowed(self):
        for field in ("explicit_target_sm", "user_env_target_sm", "tls_target_sm",
                      "default_policy_target_sm", "device_cc_sm", "legacy_auto_profile_sm"):
            for bad in (True, False, 86.0, "86", 30, 88):
                args = {"explicit_target_sm": 90, field: bad}
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    resolve_module_target(**args)
        with self.assertRaises(ValueError):
            resolve_module_target(device_cc_sm=None)

    def test_validates_disabled_rules_and_rows_after_match(self):
        first = {"id": "first", "target_sm": 86}
        for bad in (None, True, 80.0, 82):
            for enabled in (False, True):
                row = {"id": "other", "enabled": enabled, "target_sm": bad}
                with self.subTest(row=row), self.assertRaises(ValueError):
                    resolve_module_target(explicit_target_sm=90, rules=[first, row])

    def test_rule_shape_and_module_inputs(self):
        row = {"id": "one", "target_sm": 70}
        for rules in ({}, [None], [{}], [row, row], [dict(row, id="")], [dict(row, enabled=1)],
                      [dict(row, match_library=1)], [dict(row, module_sha256_prefix=False)]):
            with self.subTest(rules=rules), self.assertRaises(ValueError):
                resolve_module_target(rules=rules)
        for args in ({"module_library": None}, {"module_sha256": 123}):
            with self.assertRaises(ValueError):
                resolve_module_target(**args)


class AttributeTests(unittest.TestCase):
    def test_all_supported_attributes(self):
        info = dict(max_threads=512, static_slm=2048, local_bytes=16, num_regs=19,
                    ptx_version=85, selected_ptx_arch=80, max_dynamic_smem=32768, carveout=-1)
        for attrib, value in enumerate((512, 2048, 0, 16, 19, 85, 80, 0, 32768, -1)):
            with self.subTest(attrib=attrib):
                self.assertEqual(function_attribute_read(attrib, info),
                                 {"ok": True, "error_code": 0, "value": value})

    def test_request_does_not_override_selected_ptx_metadata(self):
        resolution = resolve_module_target(user_env_target_sm=86, tls_target_sm=61)
        image = dict(entry(80, 85, "selected"), text=".version 8.5\n.target sm_80")
        result = select_ptx_entry([image], resolution["selected_target_sm"])
        self.assertEqual((result["requested_target_sm"], result["match_kind"]), (86, "below"))
        metadata = parse_ptx_metadata(result["entry"]["text"])
        info = dict(resolution, selected_ptx_arch=metadata["target_arch"],
                    ptx_version=metadata["ptx_version"])
        self.assertEqual(function_attribute_read(5, info)["value"], 85)
        self.assertEqual(function_attribute_read(6, info)["value"], 80)
        self.assertEqual(function_attribute_read(6, dict(info, binary_version=75))["value"], 75)

    def test_header_ranks_the_entry_but_text_supplies_binary_version(self):
        image = dict(entry(86, 82, "header"), text=".version 8.2\n.target sm_75")
        result = select_ptx_entry([entry(80, 85, "other"), image], 86)
        self.assertEqual((result["match_kind"], result["selected_arch"]), ("exact", 86))
        metadata = parse_ptx_metadata(result["entry"]["text"])
        info = {"selected_ptx_arch": metadata["target_arch"]}
        self.assertEqual(function_attribute_read(6, info)["value"], 75)

    def test_unknown_measurements_fail_and_zero_is_data(self):
        unsupported = {"ok": False, "error_code": 801, "value": None}
        for attrib, field in ((4, "num_regs"), (5, "ptx_version"), (6, "selected_ptx_arch")):
            for info in ({}, {field: None}):
                self.assertEqual(function_attribute_read(attrib, info), unsupported)
            self.assertEqual(function_attribute_read(attrib, {field: 0}),
                             {"ok": True, "error_code": 0, "value": 0})
        info = {"selected_ptx_arch": 86, "binary_version": None}
        self.assertEqual(function_attribute_read(6, info), unsupported)

    def test_unknown_attribute_code_and_invalid_info(self):
        for attrib in (-1, 10, 999, False, 4.0):
            self.assertEqual(function_attribute_read(attrib, {}),
                             {"ok": False, "error_code": 1, "value": None})
        with self.assertRaises(ValueError):
            function_attribute_read(0, None)


if __name__ == "__main__":
    unittest.main()
