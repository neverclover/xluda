"""Hand-calculated CPU reference cases for the zeModuleCreate retry policy."""

import unittest

from tools import ze_result_retry_policy as policy


class ResultCodeTests(unittest.TestCase):
    def test_level_zero_constants(self):
        self.assertEqual(policy.ZE_RESULT_SUCCESS, 0)
        self.assertEqual(policy.ZE_RESULT_ERROR_DEVICE_LOST, 0x70000001)
        self.assertEqual(policy.ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY, 0x70000002)
        self.assertEqual(policy.ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY, 0x70000003)
        self.assertEqual(policy.ZE_RESULT_ERROR_MODULE_BUILD_FAILURE, 0x70000004)
        self.assertEqual(policy.ZE_RESULT_ERROR_MODULE_LINK_FAILURE, 0x70000005)
        self.assertEqual(policy.ZE_RESULT_ERROR_UNSUPPORTED_VERSION, 0x78000002)
        self.assertEqual(policy.ZE_RESULT_ERROR_UNSUPPORTED_FEATURE, 0x78000003)
        self.assertEqual(policy.ZE_RESULT_ERROR_INVALID_ARGUMENT, 0x78000004)
        self.assertEqual(policy.ZE_RESULT_ERROR_INVALID_NATIVE_BINARY, 0x7800000F)
        self.assertEqual(policy.ZE_RESULT_ERROR_INVALID_MODULE_UNLINKED, 0x78000018)

    def test_cuda_constants(self):
        self.assertEqual(policy.CUDA_SUCCESS, 0)
        self.assertEqual(policy.CUDA_ERROR_INVALID_VALUE, 1)
        self.assertEqual(policy.CUDA_ERROR_OUT_OF_MEMORY, 2)
        self.assertEqual(policy.CUDA_ERROR_INVALID_IMAGE, 200)
        self.assertEqual(policy.CUDA_ERROR_ASSERT, 710)
        self.assertEqual(policy.CUDA_ERROR_LAUNCH_FAILED, 719)
        self.assertEqual(policy.CUDA_ERROR_NOT_SUPPORTED, 801)
        self.assertEqual(policy.CUDA_ERROR_UNKNOWN, 999)

    def test_unsigned_boundaries_preserve_all_bits(self):
        for code in (0, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF):
            with self.subTest(code=code):
                self.assertIs(policy.validate_ze_result(code), code)

    def test_invalid_codes_rejected_before_lookup(self):
        for check in (
            policy.validate_ze_result,
            policy.is_recoverable_module_load_failure,
            policy.map_ze_module_error,
        ):
            for code in (-1, 0x100000000, True, False, 0.0, "0", None):
                with self.subTest(check=check.__name__, code=code):
                    with self.assertRaises(ValueError):
                        check(code)

    def test_cuda_mapping_by_raw_result(self):
        cases = (
            (0, 0),
            (0x70000001, 719),
            (0x70000002, 2),
            (0x70000003, 2),
            (0x70000004, 200),
            (0x70000005, 200),
            (0x78000002, 801),
            (0x78000003, 801),
            (0x78000004, 999),
            (0x7800000F, 200),
            (0x78000018, 200),
            (0xFFFFFFFF, 999),
        )
        for code, expected in cases:
            with self.subTest(code=code):
                self.assertEqual(policy.map_ze_module_error(code), expected)


class RecoverabilityTests(unittest.TestCase):
    def test_production_set_is_exact_and_immutable(self):
        self.assertIsInstance(policy.PRODUCTION_RECOVERABLE_ZE_RESULTS, frozenset)
        self.assertEqual(
            policy.PRODUCTION_RECOVERABLE_ZE_RESULTS,
            {0x7800000F, 0x70000004, 0x78000018, 0x78000002},
        )

    def test_success_is_never_recoverable(self):
        self.assertIs(policy.is_recoverable_module_load_failure(0), False)
        self.assertIs(policy.is_recoverable_module_load_failure(0, {0, 1}), False)

    def test_custom_codes_replace_production_membership(self):
        custom = {0xFFFFFFFF, 0x70000001}
        self.assertIs(policy.is_recoverable_module_load_failure(0xFFFFFFFF, custom), True)
        self.assertIs(policy.is_recoverable_module_load_failure(0x70000001, custom), True)
        self.assertIs(policy.is_recoverable_module_load_failure(0x70000004, custom), False)
        self.assertIs(policy.is_recoverable_module_load_failure(0x70000001), False)

    def test_high_bit_is_significant(self):
        self.assertIs(policy.is_recoverable_module_load_failure(0xF800000F), False)
        self.assertIs(
            policy.is_recoverable_module_load_failure(0x7800000F, {0xF800000F}), False
        )

    def test_invalid_policy_member_rejected_even_with_valid_match(self):
        for bad in (-1, True, False, 1.0, 0x100000000, "1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    policy.is_recoverable_module_load_failure(7, {7, bad})

    def test_bool_and_int_subclasses_rejected_as_results_and_policy_members(self):
        class DerivedCode(int):
            pass

        for bad in (True, False, DerivedCode(0), DerivedCode(0x70000001)):
            with self.subTest(source="result", bad=bad):
                with self.assertRaises(ValueError):
                    policy.validate_ze_result(bad)
            with self.subTest(source="policy", bad=bad):
                with self.assertRaises(ValueError):
                    policy.is_recoverable_module_load_failure(7, {7, bad})


class ModuleLoadPlanTests(unittest.TestCase):
    def assertSingleLoad(self, plan, *, compiles, success, ze, cu):
        self.assertEqual(plan, {
            "loader_calls": 1,
            "compile_calls": compiles,
            "invalidate_cache_before_retry": False,
            "cache_key_deleted_before_recompile": False,
            "final_success": success,
            "final_ze_result": ze,
            "final_cu_result": cu,
            "retry_attempted": False,
            "replacement_image_cached_even_if_second_load_fails": False,
        })

    def assertRetried(self, plan, *, compiles, success, ze, cu):
        self.assertEqual(plan, {
            "loader_calls": 2,
            "compile_calls": compiles,
            "invalidate_cache_before_retry": True,
            "cache_key_deleted_before_recompile": True,
            "final_success": success,
            "final_ze_result": ze,
            "final_cu_result": cu,
            "retry_attempted": True,
            "replacement_image_cached_even_if_second_load_fails": True,
        })

    def test_initial_success_on_hit_and_miss(self):
        for hit, compiles in ((True, 0), (False, 1)):
            with self.subTest(hit=hit):
                plan = policy.plan_module_load_attempts(
                    cache_hit_initial=hit, initial_ze_result=0
                )
                self.assertSingleLoad(plan, compiles=compiles, success=True, ze=0, cu=0)

    def test_each_production_failure_recompiles_once_on_hit_and_miss(self):
        # First result, initial cache hit, total compiler calls.
        cases = (
            (0x7800000F, True, 1),
            (0x7800000F, False, 2),
            (0x70000004, True, 1),
            (0x70000004, False, 2),
            (0x78000018, True, 1),
            (0x78000018, False, 2),
            (0x78000002, True, 1),
            (0x78000002, False, 2),
        )
        for first, hit, compiles in cases:
            with self.subTest(first=first, hit=hit):
                plan = policy.plan_module_load_attempts(
                    cache_hit_initial=hit, initial_ze_result=first, retry_ze_result=0
                )
                self.assertRetried(plan, compiles=compiles, success=True, ze=0, cu=0)

    def test_nonrecoverable_first_failure_preserves_entry(self):
        # Link and feature failures share CUDA statuses with recoverable errors.
        cases = (
            (0x70000001, 719),
            (0x70000002, 2),
            (0x70000003, 2),
            (0x70000005, 200),
            (0x78000004, 999),
            (0x78000003, 801),
            (0xFFFFFFFF, 999),
        )
        for first, cu in cases:
            for hit, compiles in ((True, 0), (False, 1)):
                with self.subTest(first=first, hit=hit):
                    plan = policy.plan_module_load_attempts(
                        cache_hit_initial=hit, initial_ze_result=first
                    )
                    self.assertSingleLoad(
                        plan, compiles=compiles, success=False, ze=first, cu=cu
                    )

    def test_second_recoverable_failure_is_terminal(self):
        plan = policy.plan_module_load_attempts(
            cache_hit_initial=True, initial_ze_result=0x70000004, retry_ze_result=0x78000002
        )
        self.assertRetried(plan, compiles=1, success=False, ze=0x78000002, cu=801)

    def test_failed_second_load_keeps_replacement_after_miss(self):
        plan = policy.plan_module_load_attempts(
            cache_hit_initial=False, initial_ze_result=0x7800000F, retry_ze_result=0x70000003
        )
        self.assertRetried(plan, compiles=2, success=False, ze=0x70000003, cu=2)

    def test_custom_policy_retries_unsigned_maximum(self):
        plan = policy.plan_module_load_attempts(
            cache_hit_initial=True, initial_ze_result=0xFFFFFFFF,
            retry_ze_result=0x80000000, recoverable_codes={0xFFFFFFFF},
        )
        self.assertRetried(plan, compiles=1, success=False, ze=0x80000000, cu=999)

    def test_empty_policy_disables_retry(self):
        plan = policy.plan_module_load_attempts(
            cache_hit_initial=True, initial_ze_result=0x7800000F, recoverable_codes=frozenset()
        )
        self.assertSingleLoad(plan, compiles=0, success=False, ze=0x7800000F, cu=200)

    def test_missing_second_result_rejected(self):
        with self.assertRaises(ValueError):
            policy.plan_module_load_attempts(cache_hit_initial=False, initial_ze_result=0x78000018)

    def test_extra_second_result_rejected_even_when_zero(self):
        for first in (0, 0x70000001):
            with self.subTest(first=first):
                with self.assertRaises(ValueError):
                    policy.plan_module_load_attempts(
                        cache_hit_initial=True, initial_ze_result=first, retry_ze_result=0
                    )

    def test_invalid_result_rejected_on_either_load(self):
        for bad in (-1, True, False, 0x100000000, 0.0):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    policy.plan_module_load_attempts(cache_hit_initial=True, initial_ze_result=bad)
                with self.assertRaises(ValueError):
                    policy.plan_module_load_attempts(
                        cache_hit_initial=True, initial_ze_result=0x70000004, retry_ze_result=bad
                    )

    def test_cache_hit_requires_bool(self):
        for bad in (0, 1, None, "False"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    policy.plan_module_load_attempts(cache_hit_initial=bad, initial_ze_result=0)

    def test_device_lost_override_replaces_the_production_policy(self):
        lost = policy.ZE_RESULT_ERROR_DEVICE_LOST
        custom = {lost}
        self.assertTrue(lost not in policy.PRODUCTION_RECOVERABLE_ZE_RESULTS)
        self.assertIs(policy.is_recoverable_module_load_failure(lost, custom), True)
        retried = policy.plan_module_load_attempts(
            cache_hit_initial=True, initial_ze_result=lost,
            retry_ze_result=0, recoverable_codes=custom,
        )
        self.assertRetried(retried, compiles=1, success=True, ze=0, cu=0)
        excluded = policy.plan_module_load_attempts(
            cache_hit_initial=True, initial_ze_result=0x70000004, recoverable_codes=custom
        )
        self.assertSingleLoad(excluded, compiles=0, success=False, ze=0x70000004, cu=200)
        self.assertIs(policy.is_recoverable_module_load_failure(lost), False)

    def test_retry_result_forbidden_on_each_no_retry_branch(self):
        cases = (
            (0, None),
            (0, {0}),
            (0x70000001, None),
            (0x7800000F, frozenset()),
            (0x70000004, {0x70000001}),
        )
        for first, codes in cases:
            for hit in (True, False):
                for second in (0, 0x70000003):
                    with self.subTest(first=first, codes=codes, hit=hit, second=second):
                        with self.assertRaises(ValueError):
                            policy.plan_module_load_attempts(
                                cache_hit_initial=hit, initial_ze_result=first,
                                retry_ze_result=second, recoverable_codes=codes,
                            )

    def test_explicit_none_rejected_on_each_retry_branch(self):
        cases = (
            (0x7800000F, None),
            (0x70000004, None),
            (0x78000018, None),
            (0x78000002, None),
            (0x70000001, {0x70000001}),
        )
        for first, codes in cases:
            for hit in (True, False):
                with self.subTest(first=first, codes=codes, hit=hit):
                    with self.assertRaises(ValueError):
                        policy.plan_module_load_attempts(
                            cache_hit_initial=hit, initial_ze_result=first,
                            retry_ze_result=None, recoverable_codes=codes,
                        )

    def test_cache_hit_retry_changes_compile_count_from_zero_to_one(self):
        first_only = policy.plan_module_load_attempts(
            cache_hit_initial=True, initial_ze_result=0x7800000F, recoverable_codes=frozenset()
        )
        retried = policy.plan_module_load_attempts(
            cache_hit_initial=True, initial_ze_result=0x7800000F, retry_ze_result=0
        )
        self.assertEqual((first_only["compile_calls"], retried["compile_calls"]), (0, 1))
        self.assertEqual((first_only["loader_calls"], retried["loader_calls"]), (1, 2))

    def test_large_custom_policy_stops_after_two_matching_failures(self):
        codes = frozenset(range(0xFFFFF000, 0x100000000))
        self.assertIs(policy.is_recoverable_module_load_failure(0xFFFFEFFF, codes), False)
        plan = policy.plan_module_load_attempts(
            cache_hit_initial=False, initial_ze_result=0xFFFFF000,
            retry_ze_result=0xFFFFFFFF, recoverable_codes=codes,
        )
        self.assertRetried(plan, compiles=2, success=False, ze=0xFFFFFFFF, cu=999)


if __name__ == "__main__":
    unittest.main()
