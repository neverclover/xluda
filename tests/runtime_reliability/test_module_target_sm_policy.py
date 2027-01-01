"""CPU-only tests for module-level target SM policy and nested contexts."""

import random
import unittest

from tools.module_target_sm_policy import (
    DEFAULT_DEVICE_CC_SM,
    SUPPORTED_TARGET_SM,
    ModuleTargetPolicy,
    TlsTargetContextStack,
    compute_module_compile_key,
)


HASH = "ab12" * 16


def rule(rule_id, target, *, library=None, prefix=None, enabled=True):
    return {
        "id": rule_id,
        "match_library": library,
        "module_sha256_prefix": prefix,
        "target_sm": target,
        "enabled": enabled,
    }


class ModuleTargetPolicyTests(unittest.TestCase):
    def test_constants_and_empty_policy_device_fallback(self):
        self.assertEqual(DEFAULT_DEVICE_CC_SM, 86)
        self.assertEqual(SUPPORTED_TARGET_SM, (61, 70, 75, 80, 86, 87, 89, 90))
        resolved = ModuleTargetPolicy().resolve(module_library="core", module_hash=HASH)
        self.assertEqual(resolved["selected_target_sm"], 86)
        self.assertEqual(resolved["source"], "device_cc_fallback")
        self.assertEqual(resolved["device_cc_sm"], 86)

    def test_first_match_order_and_disabled_rule(self):
        policy = ModuleTargetPolicy(
            [
                rule("disabled", 61, library="llama", enabled=False),
                rule("first", 70, library="llama"),
                rule("second", 80, library="llama"),
            ]
        )
        result = policy.resolve(module_library="llama_cpp", module_hash=HASH)
        self.assertEqual(result["selected_target_sm"], 70)
        self.assertEqual(result["source"], "module_rule:first")
        self.assertEqual(result["matched_rule_id"], "first")

    def test_module_hash_prefix_matching_is_case_insensitive(self):
        policy = ModuleTargetPolicy([rule("prefix", 61, prefix="AB12")])
        result = policy.resolve(module_library="other", module_hash=HASH.upper())
        self.assertEqual(result["selected_target_sm"], 61)
        self.assertEqual(result["matched_rule_id"], "prefix")

    def test_module_hash_prefix_mixed_case_is_normalized(self):
        policy = ModuleTargetPolicy([rule("mixed-prefix", 70, prefix="aB12cD")])
        result = policy.resolve(module_library="unused", module_hash=("AB12CD" + "ef" * 29))
        self.assertEqual(result["selected_target_sm"], 70)
        self.assertEqual(result["matched_rule_id"], "mixed-prefix")

    def test_library_substring_matching_is_case_insensitive(self):
        policy = ModuleTargetPolicy([rule("ggml", 75, library="ggml-cuda")])
        for library_name in ("GGML-CUDA", "ggml-cuda"):
            with self.subTest(library_name=library_name):
                result = policy.resolve(module_library=library_name, module_hash=HASH)
                self.assertEqual(result["selected_target_sm"], 75)
                self.assertEqual(result["matched_rule_id"], "ggml")

    def test_explicit_argument_has_highest_priority(self):
        policy = ModuleTargetPolicy([rule("r", 61)], default_target_sm=70)
        result = policy.resolve(
            module_library="lib",
            module_hash=HASH,
            explicit_target_sm=90,
            user_env_target_sm=89,
            tls_stack_target=87,
            device_cc_sm=86,
        )
        self.assertEqual(result["selected_target_sm"], 90)
        self.assertEqual(result["source"], "explicit_arg")

    def test_user_environment_overrides_tls_rule_default_and_device(self):
        policy = ModuleTargetPolicy([rule("r", 61)], default_target_sm=70)
        result = policy.resolve(
            module_library="lib",
            module_hash=HASH,
            user_env_target_sm=89,
            tls_stack_target=87,
            device_cc_sm=86,
        )
        self.assertEqual(result["selected_target_sm"], 89)
        self.assertEqual(result["source"], "user_env")

    def test_user_environment_overrides_tls_context_when_both_are_present(self):
        policy = ModuleTargetPolicy(default_target_sm=70)
        result = policy.resolve(
            module_library="lib",
            module_hash=HASH,
            tls_stack_target=80,
            user_env_target_sm=87,
        )
        self.assertEqual(result["selected_target_sm"], 87)
        self.assertEqual(result["source"], "user_env")

    def test_tls_context_overrides_rule_default_and_device(self):
        policy = ModuleTargetPolicy([rule("r", 61)], default_target_sm=70)
        result = policy.resolve(
            module_library="lib",
            module_hash=HASH,
            tls_stack_target=87,
            device_cc_sm=86,
        )
        self.assertEqual(result["selected_target_sm"], 87)
        self.assertEqual(result["source"], "tls_context")

    def test_module_rule_overrides_policy_default_and_device(self):
        policy = ModuleTargetPolicy([rule("r", 61)], default_target_sm=70)
        result = policy.resolve(module_library="lib", module_hash=HASH, device_cc_sm=86)
        self.assertEqual(result["selected_target_sm"], 61)
        self.assertEqual(result["source"], "module_rule:r")

    def test_policy_default_overrides_device_fallback(self):
        policy = ModuleTargetPolicy(default_target_sm=70)
        result = policy.resolve(module_library="lib", module_hash=HASH, device_cc_sm=86)
        self.assertEqual(result["selected_target_sm"], 70)
        self.assertEqual(result["source"], "policy_default")

    def test_device_cc_is_reported_unchanged_when_target_differs(self):
        policy = ModuleTargetPolicy([rule("legacy", 61)])
        result = policy.resolve(module_library="lib", module_hash=HASH, device_cc_sm=86)
        self.assertEqual(result["selected_target_sm"], 61)
        self.assertEqual(result["device_cc_sm"], 86)
        key = compute_module_compile_key(HASH, result["device_cc_sm"], result["selected_target_sm"])
        self.assertEqual(len(key), 64)
        self.assertNotEqual(key, compute_module_compile_key(HASH, 86, 86))

    def test_with_rules_returns_immutable_new_policy(self):
        original_rules = [rule("base", 61)]
        original = ModuleTargetPolicy(original_rules)
        snapshot = original.policy_table_snapshot()
        extended = original.with_rules([rule("added", 70)])
        original_rules[0]["target_sm"] = 90
        self.assertEqual(original.resolve(module_library="x", module_hash=HASH)["selected_target_sm"], 61)
        self.assertEqual(original.policy_table_snapshot(), snapshot)
        self.assertEqual(extended.resolve(module_library="x", module_hash=HASH)["matched_rule_id"], "base")
        self.assertNotEqual(extended.policy_table_snapshot(), snapshot)
        self.assertEqual(hash(snapshot), hash(original.policy_table_snapshot()))

    def test_duplicate_rule_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            ModuleTargetPolicy([rule("same", 61), rule("same", 70)])

    def test_invalid_rule_and_policy_arguments_are_rejected(self):
        bad_rules = [
            [{"id": "", "target_sm": 61}],
            [{"id": "x", "target_sm": True}],
            [{"id": "x", "target_sm": 62}],
            [{"id": "x", "target_sm": 61, "enabled": 1}],
        ]
        for bad in bad_rules:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ModuleTargetPolicy(bad)
        with self.assertRaises(ValueError):
            ModuleTargetPolicy(default_target_sm=True)
        with self.assertRaises(ValueError):
            ModuleTargetPolicy(allowed_targets=(True, 86))

    def test_resolve_validates_hash_and_final_target(self):
        policy = ModuleTargetPolicy(default_target_sm=70)
        for bad_hash in ("", None, 123):
            with self.subTest(bad_hash=bad_hash), self.assertRaises(ValueError):
                policy.resolve(module_library="lib", module_hash=bad_hash)
        with self.assertRaises(ValueError):
            policy.resolve(module_library="lib", module_hash=HASH, explicit_target_sm=True)
        with self.assertRaises(ValueError):
            policy.resolve(module_library="lib", module_hash=HASH, explicit_target_sm=62)
        with self.assertRaises(ValueError):
            policy.resolve(module_library="lib", module_hash=HASH, device_cc_sm=True)


class TlsTargetContextStackTests(unittest.TestCase):
    def test_nested_push_pop_restores_outer_target(self):
        stack = TlsTargetContextStack()
        outer = stack.push(61, thread_id=3)
        inner = stack.push(89, thread_id=3)
        self.assertEqual(stack.current(thread_id=3), 89)
        self.assertEqual(stack.depth(thread_id=3), 2)
        stack.pop(inner, thread_id=3)
        self.assertEqual(stack.current(thread_id=3), 61)
        stack.pop(outer, thread_id=3)
        self.assertIsNone(stack.current(thread_id=3))
        self.assertEqual(stack.depth(thread_id=3), 0)
        self.assertEqual(stack.active_token_count(), 0)

    def test_threads_have_independent_stacks(self):
        stack = TlsTargetContextStack()
        first = stack.push(61, thread_id=0)
        second = stack.push(70, thread_id=1)
        self.assertEqual(stack.current(thread_id=0), 61)
        self.assertEqual(stack.current(thread_id=1), 70)
        self.assertEqual(stack.active_token_count(), 2)
        stack.pop(first, thread_id=0)
        self.assertEqual(stack.current(thread_id=1), 70)
        stack.pop(second, thread_id=1)

    def test_interleaved_eight_thread_replay_matches_reference_stacks(self):
        stack = TlsTargetContextStack()
        reference = {thread_id: [] for thread_id in range(8)}
        tokens = {thread_id: [] for thread_id in range(8)}
        rng = random.Random(20270102)
        for _ in range(1000):
            thread_id = rng.randrange(8)
            if not reference[thread_id] or rng.random() < 0.62:
                target = rng.choice(SUPPORTED_TARGET_SM)
                token = stack.push(target, thread_id=thread_id)
                reference[thread_id].append(target)
                tokens[thread_id].append(token)
            else:
                stack.pop(tokens[thread_id].pop(), thread_id=thread_id)
                reference[thread_id].pop()
            expected_count = sum(len(values) for values in reference.values())
            self.assertEqual(stack.active_token_count(), expected_count)
            for logical_thread, values in reference.items():
                self.assertEqual(stack.depth(thread_id=logical_thread), len(values))
                self.assertEqual(stack.current(thread_id=logical_thread), values[-1] if values else None)

    def test_invalid_pops_are_atomic_and_rejected(self):
        stack = TlsTargetContextStack()
        outer = stack.push(61, thread_id=1)
        inner = stack.push(70, thread_id=1)
        before = (stack.depth(thread_id=1), stack.active_token_count(), stack.current(thread_id=1))
        with self.assertRaises(ValueError):
            stack.pop(outer, thread_id=1)
        self.assertEqual((stack.depth(thread_id=1), stack.active_token_count(), stack.current(thread_id=1)), before)
        with self.assertRaises(ValueError):
            stack.pop(inner, thread_id=2)
        self.assertEqual((stack.depth(thread_id=1), stack.active_token_count(), stack.current(thread_id=1)), before)
        with self.assertRaises(ValueError):
            stack.pop({"thread_id": 1, "seq": inner["seq"]}, thread_id=1)
        self.assertEqual((stack.depth(thread_id=1), stack.active_token_count(), stack.current(thread_id=1)), before)
        stack.pop(inner, thread_id=1)
        stack.pop(outer, thread_id=1)
        with self.assertRaises(ValueError):
            stack.pop(outer, thread_id=1)

    def test_stack_rejects_bool_bad_targets_and_thread_ids(self):
        stack = TlsTargetContextStack()
        for bad_target in (True, False, 62, "61"):
            with self.subTest(bad_target=bad_target), self.assertRaises(ValueError):
                stack.push(bad_target, thread_id=0)
        for bad_thread in (True, -1, "0"):
            with self.subTest(bad_thread=bad_thread), self.assertRaises(ValueError):
                stack.push(61, thread_id=bad_thread)
        with self.assertRaises(ValueError):
            stack.current(thread_id=-1)

    def test_forged_and_malformed_tokens_do_not_change_state(self):
        stack = TlsTargetContextStack()
        token = stack.push(61, thread_id=4)
        before = (stack.depth(thread_id=4), stack.active_token_count())
        for fake in ({}, {"thread_id": 4}, {"thread_id": 4, "seq": True}, None):
            with self.subTest(fake=fake), self.assertRaises(ValueError):
                stack.pop(fake, thread_id=4)
            self.assertEqual((stack.depth(thread_id=4), stack.active_token_count()), before)
        stack.pop(token, thread_id=4)

    def test_exception_cleanup_detects_leak_and_finally_releases(self):
        stack = TlsTargetContextStack()
        leaked_token = stack.push(61, thread_id=5)
        self.assertEqual(stack.active_token_count(), 1)
        stack.pop(leaked_token, thread_id=5)
        self.assertEqual(stack.active_token_count(), 0)

        cleanup_stack = TlsTargetContextStack()
        cleanup_token = None
        try:
            cleanup_token = cleanup_stack.push(70, thread_id=5)
            raise RuntimeError("simulated compilation failure")
        except RuntimeError:
            self.assertEqual(cleanup_stack.active_token_count(), 1)
        finally:
            cleanup_stack.pop(cleanup_token, thread_id=5)
        self.assertEqual(cleanup_stack.active_token_count(), 0)


class CompileKeyTests(unittest.TestCase):
    def test_compile_key_is_deterministic(self):
        first = compute_module_compile_key(HASH, 86, 61)
        second = compute_module_compile_key(HASH, 86, 61)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 64)
        self.assertTrue(all(character in "0123456789abcdef" for character in first))

    def test_compile_key_isolated_by_device_and_selected_target(self):
        baseline = compute_module_compile_key(HASH, 86, 61)
        self.assertNotEqual(baseline, compute_module_compile_key(HASH, 87, 61))
        self.assertNotEqual(baseline, compute_module_compile_key(HASH, 86, 70))
        self.assertNotEqual(baseline, compute_module_compile_key("cd34" * 16, 86, 61))

    def test_compile_key_rejects_bool_integer_inputs(self):
        with self.assertRaises(ValueError):
            compute_module_compile_key(HASH, True, 61)
        with self.assertRaises(ValueError):
            compute_module_compile_key(HASH, 86, False)
        with self.assertRaises(ValueError):
            compute_module_compile_key(HASH, 86.0, 61)


if __name__ == "__main__":
    unittest.main()
