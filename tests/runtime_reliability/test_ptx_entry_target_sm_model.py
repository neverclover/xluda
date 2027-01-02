"""CPU-only selection, metadata and attribute checks for the P1.3b oracle."""

import unittest
from itertools import product

from tools.module_target_sm_policy import ModuleTargetPolicy
from tools.ptx_entry_target_sm_model import (
    MATCH_KIND_CODES,
    SUPPORTED_TARGET_SM,
    design_schema_version,
    function_attribute_read,
    function_attribute_read_v1,
    parse_ptx_meta_fields,
    parse_ptx_metadata,
    resolve_module_target,
    resolve_target_from_snapshot,
    select_ptx_entry,
    validate_launch_attrs_spec,
    validate_slm_spec,
)


def entry(arch, version, name):
    return {"arch": arch, "ptx_ver": version, "id": name}


class SelectionTests(unittest.TestCase):
    def test_match_kind_abi_numbers(self):
        self.assertEqual(MATCH_KIND_CODES, {
            "exact": 1, "below": 2, "above": 3, "arch0": 4, "fallback_first": 5,
        })
        # A nonempty well-formed input always fills one of the first four buckets.
        for arch, code in ((86, 1), (61, 2), (87, 3), (0, 4)):
            result = select_ptx_entry([entry(arch, 0, "only")], 86)
            self.assertEqual(MATCH_KIND_CODES[result["match_kind"]], code)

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
    """Original strict measurement API. Driver defaults are tested separately."""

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
        self.assertEqual(function_attribute_read_v1(6, info)["value"], 86)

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


class SnapshotTests(unittest.TestCase):
    def test_all_flag_combinations(self):
        expected = [
            (87, 4), (72, 3), (50, 2), (50, 2),
            (52, 1), (52, 1), (52, 1), (52, 1),
        ]
        for flags, result in zip(product((0, 1), repeat=3), expected, strict=True):
            explicit, env, tls = flags
            with self.subTest(flags=flags):
                self.assertEqual(resolve_target_from_snapshot(52, explicit, 50, env, 72, tls, 87), result)

    def test_bounded_input_endpoints_and_inactive_slots(self):
        for sm in (30, 50, 52, 60, 72, 88, 120):
            self.assertEqual(resolve_target_from_snapshot(sm, 1, 61, 1, 86, 1, 75), (sm, 1))
            self.assertEqual(resolve_target_from_snapshot(0, 0, 0, 0, sm, 1, 86), (sm, 3))
        self.assertEqual(resolve_target_from_snapshot(121, 0, 0, 0, 29, 0, 61), (61, 4))

    def test_env_and_cc_are_passed_through(self):
        for sm in (10, 50, 61, 87, 121, 999):
            self.assertEqual(resolve_target_from_snapshot(0, 0, sm, 1, 86, 1, 61), (sm, 2))
            self.assertEqual(resolve_target_from_snapshot(0, 0, 0, 0, 0, 0, sm), (sm, 4))
        # The pure ABI trusts has_env. Real parsed overrides are positive.
        self.assertEqual(resolve_target_from_snapshot(0, 0, 0, 1, 0, 0, 86), (0, 2))

    def test_bad_flags_rejected_even_when_shadowed(self):
        for slot, bad in product((1, 3, 5), (-1, 2, True, False, 1.0, "0", None)):
            args = [86, 1, 75, 1, 61, 1, 87]
            args[slot] = bad
            with self.subTest(args=args), self.assertRaises(ValueError):
                resolve_target_from_snapshot(*args)

    def test_active_explicit_and_tls_validated_before_selection(self):
        for slot, bad in product((0, 4), (0, 29, 121, True, 61.0, "86")):
            args = [86, 1, 75, 1, 61, 1, 87]
            args[slot] = bad
            with self.subTest(args=args), self.assertRaises(ValueError):
                resolve_target_from_snapshot(*args)

    def test_env_and_cc_validation_even_when_unused(self):
        for bad in (None, 61.0, True, False, "61"):
            with self.assertRaises(ValueError):
                resolve_target_from_snapshot(86, 1, bad, 0, 0, 0, 61)
        for bad in (None, 0, -1, 61.0, True, "61"):
            with self.assertRaises(ValueError):
                resolve_target_from_snapshot(86, 1, 0, 0, 0, 0, bad)


class MetadataAbiTests(unittest.TestCase):
    def test_first_visible_header_with_comments_bom_and_crlf(self):
        text = ('\ufeff// .target sm_50\r\n/* .version 6.0\n.target sm_61 */\r\n'
                '.file 1 " .version 1.0 .target sm_60 "\r\n'
                '.version\t8.5\r\n.target sm_86,debug\r\n.version 9.0\n.target sm_90')
        self.assertEqual(parse_ptx_meta_fields(text), (85, 86))

    def test_numeric_prefix_and_repository_version_formula(self):
        # fatbin_parser.cpp:372-400 consumes decimal prefixes and all minor digits.
        self.assertEqual(parse_ptx_meta_fields(".version 10.02\n.target sm_90a"), (102, 90))
        self.assertEqual(parse_ptx_meta_fields(".version 8.10\n.target sm_100f"), (90, 100))
        self.assertEqual(parse_ptx_meta_fields(".version 8\n.target\tsm_80"), (80, 80))
        self.assertEqual(parse_ptx_meta_fields(".version 8.5\n.target sm_86,debug"), (85, 86))

    def test_missing_invalid_and_unrepresentable_fields_are_independent(self):
        cases = [
            ("", (0, 0)), (".version 7.8", (78, 0)), (".target sm_52", (0, 52)),
            (".version bad\n.target sm_61", (0, 61)),
            (".version 8.5\0.target sm_90", (85, 0)),
            (".target compute_80,sm_86\n.target sm_90", (0, 0)),
            (".target\nsm_86", (0, 0)), (".target, sm_80", (0, 0)),
            (".version 214748364.8\n.target sm_80", (0, 80)),
            (".version 8.0\n.target sm_2147483648", (80, 0)),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(parse_ptx_meta_fields(text), expected)
        for bad in (None, b".target sm_86", 86):
            with self.assertRaises(ValueError):
                parse_ptx_meta_fields(bad)

    def test_target_prefix_offset_limit(self):
        self.assertEqual(parse_ptx_meta_fields(".target" + " " * 57 + "sm_75"), (0, 75))
        self.assertEqual(parse_ptx_meta_fields(".target" + " " * 58 + "sm_75"), (0, 0))


class DriverAttributeTests(unittest.TestCase):
    def test_one_driver_contract_for_all_codes(self):
        info = dict(max_wg_size=512, local_mem_bytes=2048, private_mem_bytes=12, spill_mem_bytes=4,
                    selected_ptx_version=85, selected_ptx_arch=80, selected_target_sm=61,
                    max_dynamic_smem=32768, preferred_smem_carveout=50)
        for code, expected in enumerate((512, 2048, 0, 16, 32, 85, 86, 0, 32768, 50)):
            with self.subTest(code=code):
                self.assertEqual(function_attribute_read_v1(code, info),
                                 {"ok": True, "error_code": 0, "value": expected})
        for code in (-1, 10, 999):
            self.assertEqual(function_attribute_read_v1(code, {}),
                             {"ok": False, "error_code": 1, "value": None})

    def test_defaults_and_header_body_separation(self):
        for code, value in ((0, 1024), (4, 32), (5, 80), (6, 86), (9, -1)):
            self.assertEqual(function_attribute_read_v1(code, {})["value"], value)
        image = dict(entry(80, 85, 1), text=".version 8.5\n.target sm_75")
        chosen = select_ptx_entry([image], 86)
        version, arch = parse_ptx_meta_fields(chosen["entry"]["text"])
        info = dict(selected_ptx_version=version, selected_ptx_arch=arch)
        self.assertEqual((chosen["requested_target_sm"], chosen["selected_arch"], arch), (86, 80, 75))
        self.assertEqual(function_attribute_read_v1(5, info)["value"], 85)
        self.assertEqual(function_attribute_read_v1(6, info)["value"], 86)

    def test_strict_input_ranges_and_driver_local_sum(self):
        for invalid in (True, "16", -5, 1 << 40):
            self.assertEqual(function_attribute_read(3, {"local_bytes": invalid}),
                             {"ok": False, "error_code": 1, "value": None})
        for invalid in (-2, 101):
            self.assertEqual(function_attribute_read(9, {"carveout": invalid})["error_code"], 1)
        info = {"private_mem_bytes": 0xFFFFFFFF, "spill_mem_bytes": 2}
        self.assertEqual(function_attribute_read_v1(3, info)["value"], 1)


class SlmTests(unittest.TestCase):
    def test_dynamic_and_combined_hardware_limits(self):
        for static, dynamic, status in ((0, 65536, 0), (0, 65537, 1),
                                        (16384, 49152, 0), (16384, 49153, 1),
                                        (65536, 0, 0), (65536, 1, 1), (65537, 0, 1)):
            with self.subTest(static=static, dynamic=dynamic):
                self.assertEqual(validate_slm_spec(static, dynamic, 0xFFFFFFFF, 65536), status)
        self.assertEqual(validate_slm_spec(0, 8192, 8192, 65536), 0)
        self.assertEqual(validate_slm_spec(0, 8193, 8192, 65536), 1)

    def test_widened_sum_does_not_wrap(self):
        top = 0xFFFFFFFF
        self.assertEqual(validate_slm_spec(0, top, top, top), 0)
        self.assertEqual(validate_slm_spec(1, top, top, top), 1)
        self.assertEqual(validate_slm_spec(top, top, top, top), 1)

    def test_all_slots_are_uint32(self):
        for index, bad in product(range(4), (True, False, -1, 1 << 32, 0.0, "10", None)):
            args = [0, 0, 65536, 65536]
            args[index] = bad
            with self.subTest(args=args), self.assertRaises(ValueError):
                validate_slm_spec(*args)


class LaunchAttributeTests(unittest.TestCase):
    def test_count_and_null_pointer_contract(self):
        hints = [7]
        self.assertEqual(validate_launch_attrs_spec([], 33, hints), 1)
        self.assertEqual(hints, [7])
        self.assertEqual(validate_launch_attrs_spec(None, 1, hints), 1)
        self.assertEqual(hints, [7])
        self.assertEqual(validate_launch_attrs_spec(None, 0, hints), 0)
        self.assertEqual(hints, [0])
        self.assertEqual(validate_launch_attrs_spec([None], 0, hints), 0)
        self.assertEqual(hints, [0])
        self.assertEqual(validate_launch_attrs_spec([{"id": 1}] * 32, 32, hints), 0)
        self.assertEqual(hints, [32])

    def test_hints_ignore_and_trivial_cluster(self):
        items = [{"id": 0}, {"id": 1}, {"id": 4, "u0": 1, "u1": 1, "u2": 1},
                 {"id": 8, "i0": -5}, {"id": 14, "i0": -1}, {"id": 14}, {"id": 14, "i0": 100}]
        hints = []
        self.assertEqual(validate_launch_attrs_spec(items, len(items), hints), 0)
        self.assertEqual(hints, [5])
        self.assertEqual(validate_launch_attrs_spec([items[2]], 1, hints), 0)
        self.assertEqual(hints, [0])

    def test_cluster_malformed_vs_unsupported_and_no_partial_write(self):
        for xyz, expected in (((0, 1, 1), 1), ((2, 0, 1), 1), ((1, 1, 0), 1),
                              ((2, 1, 1), 801), ((1, 2, 1), 801), ((1, 1, 2), 801)):
            hints = [31]
            cluster = dict(id=4, u0=xyz[0], u1=xyz[1], u2=xyz[2])
            with self.subTest(xyz=xyz):
                self.assertEqual(validate_launch_attrs_spec([{"id": 1}, cluster], 2, hints), expected)
                self.assertEqual(hints, [31])

    def test_known_unsupported_attributes(self):
        for kind in (2, 3, 5, 6, 7, 9, 10, 11, 12, 13):
            hints = [9]
            with self.subTest(kind=kind):
                self.assertEqual(validate_launch_attrs_spec([{"id": 8}, {"id": kind}], 2, hints), 801)
                self.assertEqual(hints, [9])

    def test_bad_id_and_carveout_do_not_commit_hints(self):
        for bad in ({"id": -1}, {"id": 15}, {"id": 14, "i0": 101}, {"id": 14, "i0": -2}):
            hints = [42]
            with self.subTest(bad=bad):
                self.assertEqual(validate_launch_attrs_spec([{"id": 1}, bad], 2, hints), 1)
                self.assertEqual(hints, [42])

    def test_tail_ignored_and_first_error_wins(self):
        hints = [9]
        self.assertEqual(validate_launch_attrs_spec([{"id": 8}, None], 1, hints), 0)
        self.assertEqual(hints, [1])
        self.assertEqual(validate_launch_attrs_spec([{"id": 2}, {"id": 15}], 2), 801)
        self.assertEqual(validate_launch_attrs_spec([{"id": 15}, {"id": 2}], 2), 1)

    def test_invalid_python_buffers_and_field_types(self):
        for items, count in (([], 1), ({}, 1), ([None], 1), ([{}], 1),
                             ([], -1), ([], False), ([], 0.0), ([], "1")):
            with self.subTest(items=items, count=count), self.assertRaises(ValueError):
                validate_launch_attrs_spec(items, count)
        with self.assertRaises(ValueError):
            validate_launch_attrs_spec(None, 0, ())
        for key in ("id", "i0", "u0", "u1", "u2"):
            for bad in (True, "0", 0.0, None):
                with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                    validate_launch_attrs_spec([{"id": 0, key: bad}], 1)

    def test_union_fields_have_signed_and_unsigned_ranges(self):
        for key, invalid in (("i0", (-(1 << 31) - 1, 1 << 31)),
                             ("u0", (-1, 1 << 32)), ("u1", (-1, 1 << 32)), ("u2", (-1, 1 << 32))):
            for value in invalid:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    validate_launch_attrs_spec([{"id": 0, key: value}], 1)
        self.assertEqual(validate_launch_attrs_spec([{"id": 8, "i0": -(1 << 31)}], 1), 0)
        cluster = dict(id=4, u0=0xFFFFFFFF, u1=1, u2=1)
        self.assertEqual(validate_launch_attrs_spec([cluster], 1), 801)


if __name__ == "__main__":
    unittest.main()
