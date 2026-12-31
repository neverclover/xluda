"""Offline tests for the standalone PTX sm_86 policy."""

import importlib.util
import sys
import unittest
from itertools import permutations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/ptx_sm86_gates.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_ptx_sm86_gates", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class TestPtxSm86Gates(unittest.TestCase):
    def test_device_feature_policy(self):
        expected = {
            "fp16_basic": (70, "native"),
            "bf16_arith": (80, "native"),
            "tensor_core_mma_sync_f16": (80, "tier2_emulated"),
            "int8_dp4a": (61, "tier2_emulated"),
            "fp8_e4m3_e5m2_mma": (89, "unsupported_on_sm86"),
            "wgmma_hopper": (90, "unsupported_on_sm86"),
            "thread_block_cluster": (90, "unsupported_on_sm86"),
            "cp_async_bulk_tma": (90, "unsupported_on_sm86"),
            "cp_async_sm80": (80, "native"),
            "mbarrier_sm80": (80, "tier2_emulated"),
        }
        self.assertEqual(
            mod.SUPPORT_CLASSES, {"native", "tier2_emulated", "unsupported_on_sm86"}
        )
        for tag, policy in expected.items():
            with self.subTest(tag=tag):
                rule = mod.FEATURE_RULES[tag]
                self.assertEqual((rule["min_sm"], rule["support_class"]), policy)
                self.assertTrue(rule["note"].strip())

    def test_version_components_are_numeric(self):
        self.assertEqual(mod.parse_version_tuple("8.6"), (8, 6))
        self.assertEqual(mod.parse_version_tuple("7.8"), (7, 8))
        self.assertEqual(mod.parse_version_tuple("8.10"), (8, 10))
        self.assertGreater(mod.parse_version_tuple("8.10"), mod.parse_version_tuple("8.9"))
        for invalid in ("8", "a.b", "8x6", "8.5.0", "-8.6", " 8.6", "8.6\n"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                mod.parse_version_tuple(invalid)

    def test_target_names_and_suffixes(self):
        self.assertEqual(mod.parse_sm_target("sm_86"), 86)
        self.assertEqual(mod.parse_sm_target("sm_90a"), 90)
        self.assertEqual(mod.parse_sm_target("sm_100f"), 100)
        self.assertEqual(mod.parse_sm_target("compute_86"), 86)
        for invalid in ("86", "sm_8.6", "sm_90af", "sm_90b", "sm_86\n", "sm_80, sm_86"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                mod.parse_sm_target(invalid)

    def test_native_sm86(self):
        self.assertEqual(mod.DEVICE_SM, 86)
        self.assertEqual(mod.DEVICE_COMPUTE_CAP, "8.6")
        self.assertEqual(mod.MAX_SUPPORTED_PTX_ISA_VERSION, (9, 0))
        result = mod.check_ptx_compatibility(
            version="8.5", targets=["sm_86"], feature_tags=["fp16_basic", "bf16_arith"]
        )
        self.assertIs(result["ok"], True)
        self.assertEqual(result["decision"], "pass_native")
        self.assertEqual(result["reasons"], [])
        self.assertEqual(result["warnings"], [])
        self.assertEqual(result["tier2_features"], [])
        self.assertEqual(result["device_sm"], 86)
        self.assertEqual(result["version_parsed"], [8, 5])
        self.assertEqual(result["targets_sm"], [86])

    def test_lower_targets_and_one_shot_iterables(self):
        result = mod.check_ptx_compatibility(version=(9, 0), targets=["sm_70", "sm_80"])
        self.assertTrue(result["ok"])
        self.assertEqual(result["targets_sm"], [70, 80])
        self.assertEqual(result["version_parsed"], [9, 0])
        self.assertEqual(result["reasons"], [])
        mixed = mod.check_ptx_compatibility(
            version="8.10",
            targets=iter(["compute_86", "sm_61", "sm_86"]),
            feature_tags=iter(["cp_async_sm80"]),
        )
        self.assertEqual(mixed["decision"], "pass_native")
        self.assertEqual(mixed["targets_sm"], [86, 61, 86])

    def test_each_high_target_keeps_its_original_name(self):
        for target, sm in (("sm_90", 90), ("sm_90a", 90), ("sm_100f", 100), ("compute_89", 89)):
            with self.subTest(target=target):
                result = mod.check_ptx_compatibility(version="8.5", targets=[target])
                self.assertIs(result["ok"], False)
                self.assertEqual(result["decision"], "reject")
                self.assertEqual(result["targets_sm"], [sm])
                self.assertEqual(result["reasons"], [f"target_sm_above_device_sm86:{target}"])

    def test_high_target_and_all_feature_reasons(self):
        result = mod.check_ptx_compatibility(
            version="8.5",
            targets=["sm_86", "sm_89"],
            feature_tags=["wgmma_hopper", "unknown_xyz"],
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["decision"], "reject")
        self.assertEqual(result["targets_sm"], [86, 89])
        self.assertEqual(
            result["reasons"],
            [
                "feature_requires_higher_sm:wgmma_hopper",
                "target_sm_above_device_sm86:sm_89",
                "unknown_feature_tag:unknown_xyz",
                "unsupported_feature_on_sm86:wgmma_hopper",
            ],
        )

    def test_mma_sync_is_explicitly_tier2(self):
        mma = "tensor_core_mma_sync_f16"
        self.assertEqual(
            mod.FEATURE_RULES[mma]["note"],
            "PTX mma.sync currently lowered via software-emulated loops "
            "(Tier 2), not native XMX dpas",
        )
        for tags in ([mma], [mma, "fp16_basic"]):
            with self.subTest(tags=tags):
                result = mod.check_ptx_compatibility(
                    version="8.5", targets=["sm_86"], feature_tags=tags
                )
                self.assertIs(result["ok"], True)
                self.assertEqual(result["decision"], "pass_tier2_emulated")
                self.assertNotEqual(result["decision"], "pass_native")
                self.assertEqual(result["tier2_features"], [mma])
                self.assertEqual(result["warnings"], [f"tier2_emulation_not_native:{mma}"])
                self.assertEqual(result["reasons"], [])

    def test_newer_instructions_blocked_even_with_compatible_target(self):
        for tag in ("fp8_e4m3_e5m2_mma", "cp_async_bulk_tma", "thread_block_cluster"):
            with self.subTest(tag=tag):
                result = mod.check_ptx_compatibility(
                    version="8.5", targets=["sm_86"], feature_tags=[tag]
                )
                self.assertFalse(result["ok"])
                self.assertEqual(result["decision"], "reject")
                self.assertEqual(
                    result["reasons"],
                    [f"feature_requires_higher_sm:{tag}", f"unsupported_feature_on_sm86:{tag}"],
                )
                self.assertEqual(result["tier2_features"], [])

    def test_unknown_features_require_explicit_opt_in_to_warn(self):
        inputs = dict(version="8.5", targets=["sm_86"], feature_tags=["unknown_xyz"])
        rejected = mod.check_ptx_compatibility(**inputs)
        self.assertFalse(rejected["ok"])
        self.assertEqual(rejected["reasons"], ["unknown_feature_tag:unknown_xyz"])
        self.assertEqual(rejected["warnings"], [])
        warned = mod.check_ptx_compatibility(**inputs, unknown_feature_policy="warn")
        self.assertTrue(warned["ok"])
        self.assertEqual(warned["decision"], "pass_native")
        self.assertEqual(warned["warnings"], ["unknown_feature_tag:unknown_xyz"])
        self.assertEqual(warned["reasons"], [])
        with self.assertRaisesRegex(ValueError, "unknown_feature_policy"):
            mod.check_ptx_compatibility(**inputs, unknown_feature_policy="ignore")

    def test_configurable_numeric_frontend_ceiling(self):
        inputs = dict(version="10.1", targets=["sm_86"])
        rejected = mod.check_ptx_compatibility(**inputs)
        reason = "ptx_isa_version_above_frontend_limit"
        self.assertFalse(rejected["ok"])
        self.assertEqual(rejected["reasons"], [reason])
        accepted = mod.check_ptx_compatibility(**inputs, max_ptx_isa_version=(10, 1))
        self.assertTrue(accepted["ok"])
        self.assertEqual(accepted["reasons"], [])
        self.assertEqual(accepted["version_parsed"], [10, 1])
        minor = mod.check_ptx_compatibility(
            version="8.10", targets=["sm_86"], max_ptx_isa_version=(8, 9)
        )
        self.assertEqual(minor["reasons"], [reason])
        self.assertEqual(minor["version_parsed"], [8, 10])

    def test_old_version_is_only_a_warning(self):
        old = mod.check_ptx_compatibility(version=(6, 9), targets=["sm_61"])
        self.assertTrue(old["ok"])
        self.assertEqual(old["decision"], "pass_native")
        self.assertEqual(old["warnings"], ["very_old_ptx_isa_version"])
        boundary = mod.check_ptx_compatibility(version="7.0", targets=["sm_61"])
        self.assertEqual(boundary["warnings"], [])

    def test_rejection_keeps_sorted_unique_diagnostics_and_tier2_tags(self):
        tags = ["wgmma_hopper", "wgmma_hopper", "mbarrier_sm80", "int8_dp4a", "int8_dp4a"]
        result = mod.check_ptx_compatibility(
            version="6.9", targets=["sm_90", "sm_90"], feature_tags=tags
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["decision"], "reject")
        self.assertEqual(
            result["reasons"],
            [
                "feature_requires_higher_sm:wgmma_hopper",
                "target_sm_above_device_sm86:sm_90",
                "unsupported_feature_on_sm86:wgmma_hopper",
            ],
        )
        self.assertEqual(result["tier2_features"], ["int8_dp4a", "mbarrier_sm80"])
        self.assertEqual(
            result["warnings"],
            [
                "tier2_emulation_not_native:int8_dp4a",
                "tier2_emulation_not_native:mbarrier_sm80",
                "very_old_ptx_isa_version",
            ],
        )

    def test_missing_target_keeps_other_diagnostics(self):
        result = mod.check_ptx_compatibility(version="8.5", targets=[])
        self.assertFalse(result["ok"])
        self.assertEqual(result["decision"], "reject")
        self.assertEqual(result["reasons"], ["missing_target"])
        self.assertEqual(result["targets_sm"], [])
        combined = mod.check_ptx_compatibility(
            version="10.1", targets=iter(()), feature_tags=["unknown_xyz"]
        )
        self.assertEqual(
            combined["reasons"],
            [
                "missing_target",
                "ptx_isa_version_above_frontend_limit",
                "unknown_feature_tag:unknown_xyz",
            ],
        )

    def test_custom_rules_check_minimum_and_class_independently(self):
        rules = {
            "disabled": {"min_sm": 86, "support_class": "unsupported_on_sm86"},
            "future": {"min_sm": 87, "support_class": "native"},
            "int8_dp4a": {"min_sm": 61, "support_class": "native"},
        }
        inputs = dict(version=(8, 6), targets=["sm_86"])
        result = mod.check_ptx_compatibility(
            **inputs, feature_tags=["disabled", "future"], feature_rules=rules
        )
        self.assertFalse(result["ok"])
        self.assertEqual(
            result["reasons"],
            ["feature_requires_higher_sm:future", "unsupported_feature_on_sm86:disabled"],
        )
        native = mod.check_ptx_compatibility(
            **inputs, feature_tags=["int8_dp4a"], feature_rules=rules
        )
        self.assertEqual(native["decision"], "pass_native")
        default = mod.check_ptx_compatibility(**inputs, feature_tags=["int8_dp4a"])
        self.assertEqual(default["decision"], "pass_tier2_emulated")
        empty = mod.check_ptx_compatibility(**inputs, feature_tags=["int8_dp4a"], feature_rules={})
        self.assertEqual(empty["reasons"], ["unknown_feature_tag:int8_dp4a"])

    def test_invalid_rules_fail_even_when_unused(self):
        for rule in (
            {"min_sm": 80, "support_class": "review"},
            {"min_sm": 80, "support_class": []},
            {"min_sm": 80},
            {"support_class": "native"},
            {"min_sm": True, "support_class": "native"},
            {"min_sm": "80", "support_class": "native"},
            {"min_sm": -1, "support_class": "native"},
            None,
        ):
            with self.subTest(rule=rule), self.assertRaisesRegex(ValueError, "invalid_tag"):
                mod.check_ptx_compatibility(
                    version="8.5", targets=["sm_86"], feature_rules={"invalid_tag": rule}
                )

    def test_malformed_version_tuples_and_limits(self):
        for bad in ((8,), (8, 6, 1), (-1, 0), (8, "10"), (True, 0), [8, 6], None):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "version"):
                    mod.check_ptx_compatibility(version=bad, targets=["sm_86"])
                with self.assertRaisesRegex(ValueError, "max_ptx_isa_version"):
                    mod.check_ptx_compatibility(
                        version="8.6", targets=["sm_86"], max_ptx_isa_version=bad
                    )

    def test_malformed_targets_and_feature_inputs(self):
        with self.assertRaises(ValueError):
            mod.check_ptx_compatibility(version="8.5", targets=["sm_86", "sm_x"])
        with self.assertRaisesRegex(TypeError, "targets"):
            mod.check_ptx_compatibility(version="8.5", targets="sm_86")
        with self.assertRaisesRegex(TypeError, "feature_tags"):
            mod.check_ptx_compatibility(version="8.5", targets=["sm_86"], feature_tags="dp4a")
        with self.assertRaisesRegex(ValueError, "feature_tags"):
            mod.check_ptx_compatibility(version="8.5", targets=["sm_86"], feature_tags=[None])


class TestPtxSm86Boundaries(unittest.TestCase):
    def test_mixed_compute_86_and_sm_80_targets(self):
        targets = ["compute_86", "sm_80"]
        result = mod.check_ptx_compatibility(version="8.6", targets=targets)
        self.assertEqual(result["targets_sm"], [86, 80])
        self.assertTrue(result["ok"])
        self.assertEqual(result["decision"], "pass_native")
        self.assertEqual(result["reasons"], [])

        # Python can iterate an indexed sequence without an explicit __iter__.
        class TargetSequence:
            def __getitem__(self, index):
                return targets[index]

        indexed = mod.check_ptx_compatibility(version="8.6", targets=TargetSequence())
        self.assertEqual(indexed, result)

    def test_fp8_rejection_still_reports_tier2_inputs(self):
        mma = "tensor_core_mma_sync_f16"
        result = mod.check_ptx_compatibility(
            version="8.6",
            targets=["sm_86"],
            feature_tags=["fp8_e4m3_e5m2_mma", mma, "fp16_basic", "int8_dp4a", mma],
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["decision"], "reject")
        self.assertEqual(
            result["reasons"],
            [
                "feature_requires_higher_sm:fp8_e4m3_e5m2_mma",
                "unsupported_feature_on_sm86:fp8_e4m3_e5m2_mma",
            ],
        )
        self.assertEqual(result["tier2_features"], ["int8_dp4a", mma])
        self.assertEqual(
            result["warnings"],
            ["tier2_emulation_not_native:int8_dp4a", f"tier2_emulation_not_native:{mma}"],
        )

    def test_invalid_unknown_feature_policy_even_without_tags(self):
        for policy in ("", "WARN", "warn ", "ignore", None, 0, ["warn"], {"reject"}):
            with self.subTest(policy=policy), self.assertRaisesRegex(
                ValueError, "unknown_feature_policy"
            ):
                mod.check_ptx_compatibility(
                    version="8.6", targets=["sm_86"], unknown_feature_policy=policy
                )

    def test_feature_order_preserves_entire_result(self):
        tags = ("fp16_basic", "mbarrier_sm80", "wgmma_hopper", "unknown_xyz", "int8_dp4a")
        for policy in ("reject", "warn"):
            inputs = dict(version="8.6", targets=["sm_86"], unknown_feature_policy=policy)
            expected = mod.check_ptx_compatibility(**inputs, feature_tags=tags)
            for order in permutations(tags):
                with self.subTest(policy=policy, order=order):
                    actual = mod.check_ptx_compatibility(**inputs, feature_tags=order)
                    self.assertEqual(actual, expected)

    def test_all_feature_rules_have_valid_min_sm_and_support_class(self):
        self.assertTrue(mod.FEATURE_RULES)
        for tag, rule in mod.FEATURE_RULES.items():
            with self.subTest(tag=tag):
                self.assertIs(type(rule["min_sm"]), int)
                self.assertGreater(rule["min_sm"], 0)
                self.assertIn(
                    rule["support_class"], {"native", "tier2_emulated", "unsupported_on_sm86"}
                )


if __name__ == "__main__":
    unittest.main()
