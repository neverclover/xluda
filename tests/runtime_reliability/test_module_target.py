"""CPU-only tests for the module target policy, without loading cuda_a770."""

import importlib.util
import json
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import FrozenInstanceError
from pathlib import Path
from threading import Barrier


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "python/cuda_a770/_module_target.py"
SHA = "ab12" * 16
OTHER_SHA = "cd34" * 16
SWITCH = "CUDA_A770_MODULE_TARGET_DISABLE"


def _load_target():
    before = dict(os.environ)
    spec = importlib.util.spec_from_file_location("_test_cuda_a770_module_target", TARGET)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    # Retain only the result so a failing assertion cannot expose the environment.
    return mod, before == dict(os.environ)


mod, IMPORT_PRESERVED_ENV = _load_target()


class ModuleTargetRuleTests(unittest.TestCase):
    def test_import_and_constants(self):
        self.assertTrue(IMPORT_PRESERVED_ENV)
        self.assertEqual(mod.UNIFIED_DEFAULT_SM, 86)
        self.assertEqual(mod.DEVICE_COMPUTE_CAP, (8, 6))
        self.assertEqual(mod.device_compute_cap(), (8, 6))
        self.assertIsInstance(mod.ALLOWED_MODULE_TARGET_SMS, frozenset)
        self.assertEqual(mod.ALLOWED_MODULE_TARGET_SMS, {80, 86, 89})

    def test_parse_sm_value(self):
        for value in (86, "86", "sm_86", "compute_86", "  sm_86\n"):
            with self.subTest(value=value):
                self.assertEqual(mod.parse_sm_value(value), 86)
        self.assertEqual(mod.parse_sm_value("sm_80"), 80)
        self.assertEqual(mod.parse_sm_value("compute_89"), 89)

    def test_reject_unsupported_or_malformed_targets(self):
        for value in (
            "sm_61", 61, 75, "sm_120", 120, "abc", None, True, False, 86.0,
            "SM_86", "sm_ 86", "compute_86x", "x86", "+86", "",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                mod.parse_sm_value(value)

    def test_rule_requires_valid_selectors_and_target(self):
        with self.assertRaisesRegex(ValueError, "module_sha256 or symbol_prefix"):
            mod.ModuleTargetRule("catch-all")
        with self.assertRaisesRegex(ValueError, "rule_id"):
            mod.ModuleTargetRule("", symbol_prefix="_ZN")
        with self.assertRaisesRegex(ValueError, "symbol_prefix"):
            mod.ModuleTargetRule("blank", module_sha256=SHA, symbol_prefix="")
        for bad_sha in ("", SHA[:-1], SHA + "0", "g" * 64):
            with self.subTest(sha=bad_sha), self.assertRaisesRegex(ValueError, "module_sha256"):
                mod.ModuleTargetRule("invalid", module_sha256=bad_sha)
        with self.assertRaisesRegex(ValueError, "target_sm"):
            mod.ModuleTargetRule("legacy", symbol_prefix="_ZN", target_sm=61)

    def test_rule_normalization_and_immutability(self):
        rule = mod.ModuleTargetRule("reviewed", SHA.upper(), target_sm="compute_89")
        self.assertEqual(rule.module_sha256, SHA)
        self.assertEqual(rule.target_sm, 89)
        self.assertEqual(rule.issue_ref, "")
        self.assertTrue(rule.enabled)
        with self.assertRaises(FrozenInstanceError):
            rule.target_sm = 80

    def test_conflicts_use_normalized_sha_and_only_enabled_rules(self):
        first = mod.ModuleTargetRule("first", SHA, target_sm=80)
        conflict = mod.ModuleTargetRule("second", SHA.upper(), target_sm=89)
        with self.assertRaisesRegex(ValueError, "conflicting.*first.*80.*second.*89"):
            mod.ModuleTargetPolicy([first, conflict])
        narrower = mod.ModuleTargetRule("narrower", SHA, symbol_prefix="_ZN", target_sm=89)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            mod.ModuleTargetPolicy([first, narrower])

        duplicate = mod.ModuleTargetRule("duplicate", SHA, target_sm=80)
        inactive = mod.ModuleTargetRule("inactive", SHA, target_sm=89, enabled=False)
        policy = mod.ModuleTargetPolicy([inactive, first, duplicate])
        decision = policy.resolve_target_sm(module_sha256=SHA.upper())
        self.assertEqual(decision["target_sm"], 80)
        self.assertEqual(decision["source"], "rule_sha256:first")
        self.assertEqual(decision["rule_id"], "first")
        self.assertEqual(decision["module_sha256"], SHA)


class ModuleTargetPolicyTests(unittest.TestCase):
    def test_explicit_rule_and_default_priority(self):
        rule = mod.ModuleTargetRule("reviewed", SHA, target_sm=80)
        policy = mod.ModuleTargetPolicy([rule])
        explicit = policy.resolve_target_sm(module_sha256=SHA, explicit_sm=89)
        self.assertEqual(explicit["target_sm"], 89)
        self.assertEqual(explicit["source"], "explicit_context")
        self.assertIsNone(explicit["rule_id"])
        with self.assertRaises(ValueError):
            policy.resolve_target_sm(module_sha256=SHA, explicit_sm=61)

        matched = policy.resolve_target_sm(module_sha256=SHA)
        self.assertEqual(matched["target_sm"], 80)
        self.assertEqual(matched["source"], "rule_sha256:reviewed")
        self.assertEqual(matched["rule_id"], "reviewed")

        default = policy.resolve_target_sm(module_sha256=OTHER_SHA)
        self.assertEqual(default["target_sm"], 86)
        self.assertEqual(default["source"], "unified_default")
        self.assertIsNone(default["rule_id"])
        with self.assertRaisesRegex(ValueError, "module_sha256"):
            policy.resolve_target_sm(module_sha256="invalid")

    def test_switch_overrides_explicit_context_and_rules(self):
        rule = mod.ModuleTargetRule("reviewed", SHA, target_sm=80)
        for value in ("1", "TRUE", "On", "yes"):
            with self.subTest(value=value):
                policy = mod.ModuleTargetPolicy([rule], env={SWITCH: value})
                self.assertTrue(policy.disabled)
                for target in (89, None, "sm_61"):
                    result = policy.resolve_target_sm(module_sha256=SHA, explicit_sm=target)
                    self.assertEqual(result["target_sm"], 86)
                    self.assertEqual(result["source"], "kill_switch_default")
                    self.assertIsNone(result["rule_id"])
                    self.assertEqual(result["device_compute_cap"], [8, 6])

    def test_policy_snapshots_supplied_rules_and_switch(self):
        rules = [mod.ModuleTargetRule("reviewed", SHA, target_sm=80)]
        settings = {SWITCH: "off"}
        policy = mod.ModuleTargetPolicy(rules, env=settings)
        settings[SWITCH] = "1"
        rules.clear()
        self.assertFalse(policy.disabled)
        self.assertEqual(policy.resolve_target_sm(module_sha256=SHA)["target_sm"], 80)

    def test_reject_mistyped_policy_inputs(self):
        with self.assertRaisesRegex(TypeError, "enabled"):
            mod.ModuleTargetRule("invalid", SHA, enabled="false")
        with self.assertRaisesRegex(TypeError, "ModuleTargetRule"):
            mod.ModuleTargetPolicy([{"module_sha256": SHA}])
        with self.assertRaisesRegex(TypeError, SWITCH):
            mod.ModuleTargetPolicy(env={SWITCH: True})
        with self.assertRaisesRegex(TypeError, "kernel_symbol"):
            mod.ModuleTargetPolicy().resolve_target_sm(kernel_symbol=123)

    def test_executable_is_diagnostic_only_and_device_cap_is_fixed(self):
        rule = mod.ModuleTargetRule("transition", symbol_prefix="_ZN", target_sm="compute_89")
        policy = mod.ModuleTargetPolicy([rule])
        for symbol, expected_sm, source in (
            ("_ZNkernel", 89, "rule_symbol:transition"),
            ("other", 86, "unified_default"),
        ):
            for exe in ("blender.exe", "llama-cli.exe", None):
                with self.subTest(symbol=symbol, exe=exe):
                    result = policy.resolve_target_sm(
                        module_sha256=SHA, kernel_symbol=symbol, exe_name=exe
                    )
                    self.assertEqual(result["exe_name"], exe)
                    self.assertEqual(result["target_sm"], expected_sm)
                    self.assertEqual(result["source"], source)
                    self.assertEqual(result["kernel_symbol"], symbol)
                    self.assertEqual(result["device_compute_cap"], [8, 6])
                    self.assertEqual(mod.device_compute_cap(), (8, 6))
                    self.assertEqual(json.loads(json.dumps(result)), result)

    def test_sha_beats_prefix_and_prefix_order_is_stable(self):
        rules = [
            mod.ModuleTargetRule("inactive", symbol_prefix="_", target_sm=86, enabled=False),
            mod.ModuleTargetRule("broad", symbol_prefix="_ZN", target_sm=89),
            mod.ModuleTargetRule("specific", symbol_prefix="_ZNfoo", target_sm=80),
            mod.ModuleTargetRule("module", SHA, target_sm=80),
        ]
        policy = mod.ModuleTargetPolicy(iter(rules))
        exact = policy.resolve_target_sm(module_sha256=SHA, kernel_symbol="_ZNfoo")
        self.assertEqual(exact["source"], "rule_sha256:module")
        self.assertEqual(exact["target_sm"], 80)
        prefix = policy.resolve_target_sm(module_sha256=OTHER_SHA, kernel_symbol="_ZNfoo")
        self.assertEqual(prefix["source"], "rule_symbol:broad")
        self.assertEqual(prefix["target_sm"], 89)
        self.assertEqual(prefix["rule_id"], "broad")
        self.assertEqual(policy.resolve_target_sm(kernel_symbol="x_ZNfoo")["target_sm"], 86)

    def test_combined_rule_requires_both_selectors(self):
        both = mod.ModuleTargetRule("both", SHA, "_ZN", target_sm=89)
        policy = mod.ModuleTargetPolicy([both])
        for sha, symbol in (
            (SHA, None), (SHA, ""), (SHA, "_zn"), (OTHER_SHA, "_ZNfoo"), (None, "_ZNfoo")
        ):
            with self.subTest(sha=sha, symbol=symbol):
                miss = policy.resolve_target_sm(module_sha256=sha, kernel_symbol=symbol)
                self.assertEqual(miss["target_sm"], 86)
                self.assertEqual(miss["source"], "unified_default")
                self.assertIsNone(miss["rule_id"])

        fallback = mod.ModuleTargetRule("prefix", symbol_prefix="_ZN", target_sm=80)
        policy = mod.ModuleTargetPolicy([fallback, both])
        hit = policy.resolve_target_sm(module_sha256=SHA, kernel_symbol="_ZNfoo")
        self.assertEqual(hit["target_sm"], 89)
        self.assertEqual(hit["source"], "rule_sha256:both")
        other = policy.resolve_target_sm(module_sha256=OTHER_SHA, kernel_symbol="_ZNfoo")
        self.assertEqual(other["source"], "rule_symbol:prefix")

    def test_disabled_rules_do_not_match(self):
        policy = mod.ModuleTargetPolicy([
            mod.ModuleTargetRule("module", SHA, target_sm=80, enabled=False),
            mod.ModuleTargetRule("symbol", symbol_prefix="_ZN", target_sm=89, enabled=False),
        ])
        result = policy.resolve_target_sm(module_sha256=SHA, kernel_symbol="_ZNfoo")
        self.assertEqual(result["target_sm"], 86)
        self.assertEqual(result["source"], "unified_default")
        self.assertIsNone(result["rule_id"])


class ModuleTargetAuditTests(unittest.TestCase):
    def test_source_counts_and_ordered_exceptions(self):
        policy = mod.ModuleTargetPolicy([
            mod.ModuleTargetRule("module", SHA, target_sm=80),
            mod.ModuleTargetRule("regular", symbol_prefix="regular_", target_sm=86),
        ])
        disabled = mod.ModuleTargetPolicy(env={SWITCH: "1"})
        decisions = [
            policy.resolve_target_sm(),
            policy.resolve_target_sm(module_sha256=SHA, kernel_symbol="foo"),
            policy.resolve_target_sm(kernel_symbol="bar", explicit_sm="compute_89"),
            policy.resolve_target_sm(explicit_sm=86),
            policy.resolve_target_sm(kernel_symbol="regular_foo"),
            disabled.resolve_target_sm(explicit_sm=80),
        ]
        report = mod.audit_policy_report(iter(decisions))
        self.assertEqual(report["total"], 6)
        self.assertEqual(report["by_source"], {
            "unified_default": 1,
            "rule_sha256:module": 1,
            "explicit_context": 2,
            "rule_symbol:regular": 1,
            "kill_switch_default": 1,
        })
        self.assertEqual(report["non_default_count"], 2)
        self.assertEqual(report["exceptions"], [
            {
                "module_sha256": SHA,
                "kernel_symbol": "foo",
                "target_sm": 80,
                "source": "rule_sha256:module",
            },
            {
                "module_sha256": None,
                "kernel_symbol": "bar",
                "target_sm": 89,
                "source": "explicit_context",
            },
        ])
        self.assertIs(report["device_cc_uniform_86"], True)
        self.assertEqual(json.loads(json.dumps(report)), report)

    def test_device_drift_is_reported_without_affecting_other_decisions(self):
        policy = mod.ModuleTargetPolicy()
        altered = policy.resolve_target_sm()
        altered["device_compute_cap"][1] = 9
        fresh = policy.resolve_target_sm()
        self.assertEqual(fresh["device_compute_cap"], [8, 6])
        self.assertEqual(mod.device_compute_cap(), (8, 6))
        report = mod.audit_policy_report([altered, fresh])
        self.assertIs(report["device_cc_uniform_86"], False)
        self.assertEqual(report["non_default_count"], 0)

    def test_malformed_decisions_raise(self):
        decision = mod.ModuleTargetPolicy().resolve_target_sm()
        with self.assertRaisesRegex(TypeError, "source"):
            mod.audit_policy_report([dict(decision, source=None)])
        with self.assertRaisesRegex(TypeError, "target_sm"):
            mod.audit_policy_report([dict(decision, target_sm="86")])
        del decision["device_compute_cap"]
        with self.assertRaisesRegex(KeyError, "device_compute_cap"):
            mod.audit_policy_report([decision])

    def test_empty_report(self):
        self.assertEqual(mod.audit_policy_report([]), {
            "total": 0,
            "by_source": {},
            "non_default_count": 0,
            "exceptions": [],
            "device_cc_uniform_86": True,
        })


class ModuleTargetBoundaryTests(unittest.TestCase):
    def test_uppercase_sha_matches_in_both_directions(self):
        for stored, lookup in ((SHA.upper(), SHA), (SHA, SHA.upper())):
            with self.subTest(stored=stored, lookup=lookup):
                rule = mod.ModuleTargetRule("module", stored, target_sm=80)
                policy = mod.ModuleTargetPolicy([rule])
                result = policy.resolve_target_sm(module_sha256=lookup)
                self.assertEqual(rule.module_sha256, SHA)
                self.assertEqual(result["module_sha256"], SHA)
                self.assertEqual(result["target_sm"], 80)
                self.assertEqual(result["source"], "rule_sha256:module")

    def test_kernel_symbol_equal_to_prefix(self):
        prefix = "_ZNkernel"
        rule = mod.ModuleTargetRule("exact", symbol_prefix=prefix, target_sm=89)
        policy = mod.ModuleTargetPolicy([rule])
        hit = policy.resolve_target_sm(kernel_symbol=prefix)
        self.assertEqual(hit["target_sm"], 89)
        self.assertEqual(hit["source"], "rule_symbol:exact")
        miss = policy.resolve_target_sm(kernel_symbol=prefix[:-1])
        self.assertEqual(miss["source"], "unified_default")

    def test_same_prefix_first_declared_wins(self):
        low = mod.ModuleTargetRule("low", symbol_prefix="_ZN", target_sm=80)
        high = mod.ModuleTargetRule("high", symbol_prefix="_ZN", target_sm=89)
        for first, second in ((low, high), (high, low)):
            with self.subTest(first=first.rule_id):
                policy = mod.ModuleTargetPolicy([first, second])
                result = policy.resolve_target_sm(kernel_symbol="_ZNkernel")
                self.assertEqual(result["target_sm"], first.target_sm)
                self.assertEqual(result["rule_id"], first.rule_id)
                self.assertEqual(result["source"], f"rule_symbol:{first.rule_id}")

    def test_parse_sm_value_with_surrounding_whitespace(self):
        for text, expected in (
            (" \t80\r\n", 80),
            ("\n sm_86 \t", 86),
            ("\tcompute_89  ", 89),
            ("  compute_" + "0" * 5000 + "89\n", 89),
        ):
            with self.subTest(length=len(text), expected=expected):
                self.assertEqual(mod.parse_sm_value(text), expected)
        for bad in (" \t ", " sm_ 86 ", " compute_189 ", " 1086 ", " sm_00061 "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mod.parse_sm_value(bad)

    def test_32_threads_share_policy_without_cross_call_state(self):
        policy = mod.ModuleTargetPolicy([
            mod.ModuleTargetRule("module", SHA, target_sm=80),
            mod.ModuleTargetRule("prefix", symbol_prefix="_ZN", target_sm=89),
        ])
        initial_state = deepcopy(vars(policy))
        cases = (
            {"module_sha256": SHA, "kernel_symbol": "_ZNfoo"},
            {"module_sha256": OTHER_SHA, "kernel_symbol": "_ZNfoo"},
            {"module_sha256": SHA, "explicit_sm": "compute_89"},
            {"kernel_symbol": "other"},
        )
        expected = [policy.resolve_target_sm(**case) for case in cases]
        self.assertEqual([d["target_sm"] for d in expected], [80, 89, 89, 86])
        workers = 32
        start = Barrier(workers, timeout=30)

        def exercise(worker):
            start.wait()
            for iteration in range(64):
                index = (worker + iteration) % len(cases)
                result = policy.resolve_target_sm(**cases[index])
                self.assertEqual(result, expected[index])
                # Changing this caller's record must not affect any other caller.
                result["device_compute_cap"][1] = -1
                result["target_sm"] = -1
            return policy.resolve_target_sm(**cases[0])

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(exercise, range(workers)))
        self.assertEqual(results, [expected[0]] * workers)
        self.assertEqual(len({id(d) for d in results}), workers)
        self.assertEqual(len({id(d["device_compute_cap"]) for d in results}), workers)
        self.assertEqual(vars(policy), initial_state)
        self.assertEqual([policy.resolve_target_sm(**c) for c in cases], expected)
        self.assertEqual(mod.device_compute_cap(), (8, 6))


if __name__ == "__main__":
    unittest.main()
