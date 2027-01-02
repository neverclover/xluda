"""CPU-only contract tests for CUDA function attributes."""

from pathlib import Path
import random
import re
import unittest
from unittest.mock import Mock

from tools import cu_func_attr_policy as policy


HEADER = Path(__file__).resolve().parents[2] / "include" / "cuda_a770" / "cuda_types.h"
INVALID_ATTRIBUTES = (-1, 10, 999, None, True, False, 8.0, "9", [])


class FunctionAttributeTests(unittest.TestCase):
    def test_constants_match_cuda_types(self):
        declarations = re.findall(
            r"^\s*(CU_FUNC_ATTRIBUTE_\w+|CUDA_SUCCESS|CUDA_ERROR_\w+)\s*=\s*(\d+)\b",
            HEADER.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
        header = {name: int(value) for name, value in declarations}
        attributes = {
            name.replace("CU_FUNC_ATTRIBUTE_", "ATTR_"): value
            for name, value in header.items()
            if name.startswith("CU_FUNC_ATTRIBUTE_")
        }
        self.assertEqual(sorted(attributes.values()), list(range(10)))
        self.assertEqual(
            {name: v for name, v in vars(policy).items() if name.startswith("ATTR_")},
            attributes,
        )
        for name, expected in (
            ("CUDA_SUCCESS", 0),
            ("CUDA_ERROR_INVALID_VALUE", 1),
            ("CUDA_ERROR_INVALID_HANDLE", 400),
            ("CUDA_ERROR_NOT_SUPPORTED", 801),
        ):
            with self.subTest(name=name):
                self.assertEqual(header[name], expected)
                self.assertEqual(getattr(policy, name), header[name])

    def test_ptx_version_encoding(self):
        for major, minor, expected in ((8, 5, 85), (7, 0, 70), (1, 0, 10), (9, 99, 189)):
            with self.subTest(major=major, minor=minor):
                self.assertEqual(policy.encode_ptx_version(major, minor), expected)

    def test_ptx_version_rejects_out_of_range_components(self):
        for major, minor in ((0, 0), (-1, 1), (8, -1), (8, 100)):
            with self.subTest(major=major, minor=minor), self.assertRaises(ValueError):
                policy.encode_ptx_version(major, minor)

    def test_ptx_version_requires_non_bool_integers(self):
        for bad in (True, False, 8.0, "5", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    policy.encode_ptx_version(bad, 5)
                with self.assertRaises(ValueError):
                    policy.encode_ptx_version(8, bad)

    def test_out_written_is_strictly_bool_on_all_entry_paths(self):
        limits = {"static_slm_bytes": 16, "hw_slm_bytes": 64}
        cases = {
            "get zero": policy.check_func_entry(True, False, 4, {"num_regs": 0}),
            "null pointer": policy.check_func_entry(True, True, 4, {}),
            "invalid get handle": policy.check_func_entry(False, False, 4, {}),
            "unknown attribute": policy.check_func_entry(True, False, 10, {}),
            "unsupported": policy.check_func_entry(True, False, 4, {"num_regs": None}),
            "apply zero": policy.check_func_set_entry(True, 8, 0, **limits),
            "over budget": policy.check_func_set_entry(True, 8, 49, **limits),
            "read-only": policy.check_func_set_entry(True, 7, 1, **limits),
            "invalid set handle": policy.check_func_set_entry(False, 9, 50, **limits),
        }
        for path, result in cases.items():
            with self.subTest(path=path):
                self.assertTrue(type(result["out_written"]) is bool)
                self.assertIs(result["out_written"], result["return_code"] == 0)

    def test_bool_spec_mocks_cannot_stand_in_for_resolved_entry_flags(self):
        # Mock(spec=bool) passes isinstance checks even without a resolved flag.
        flag = Mock(spec=bool)
        with self.subTest(flag="pi_is_none"), self.assertRaises(ValueError):
            policy.check_func_entry(True, flag, 2, {})
        with self.subTest(flag="get handle"), self.assertRaises(ValueError):
            policy.check_func_entry(flag, False, 2, {})
        with self.subTest(flag="set handle"), self.assertRaises(ValueError):
            policy.check_func_set_entry(flag, 8, 0, static_slm_bytes=0, hw_slm_bytes=0)


class GetAttributeTests(unittest.TestCase):
    def assert_get(self, attrib, props, expected):
        self.assertEqual(
            policy.compute_get_value(attrib, props),
            {"ok": True, "value": expected, "error_code": 0},
        )
        self.assertEqual(
            policy.check_func_entry(True, False, attrib, props),
            {"return_code": 0, "out_written": True, "value": expected},
        )

    def assert_get_failure(self, attrib, props, code):
        self.assertEqual(
            policy.compute_get_value(attrib, props),
            {"ok": False, "value": None, "error_code": code},
        )
        self.assertEqual(
            policy.check_func_entry(True, False, attrib, props),
            {"return_code": code, "out_written": False},
        )

    def test_all_attributes_use_kernel_metadata(self):
        props = {
            "max_threads_per_block": 512,
            "static_slm_bytes": 3072,
            "const_size_bytes": 128,
            "private_mem_bytes": 64,
            "spill_mem_bytes": 12,
            "num_regs": 47,
            "ptx_major": 8,
            "ptx_minor": 5,
            "binary_version": 90,
            "cache_mode_ca": 1,
            "max_dynamic_smem_bytes": 16384,
            "preferred_carveout": 75,
        }
        expected = (512, 3072, 128, 76, 47, 85, 90, 1, 16384, 75)
        for attrib, value in enumerate(expected):
            with self.subTest(attrib=attrib):
                self.assert_get(attrib, props, value)

    def test_invalid_attribute_never_writes_zero(self):
        for attrib in INVALID_ATTRIBUTES:
            with self.subTest(attrib=attrib):
                self.assert_get_failure(attrib, {}, 1)

    def test_optional_defaults_and_private_memory_without_spills(self):
        for attrib in (2, 7, 9):
            with self.subTest(attrib=attrib):
                self.assert_get(attrib, {}, 0)
        self.assert_get(policy.ATTR_LOCAL_SIZE_BYTES, {"private_mem_bytes": 24}, 24)

    def test_missing_required_metadata_is_unsupported(self):
        for attrib in (0, 1, 3, 4, 5, 6, 8):
            with self.subTest(attrib=attrib):
                self.assert_get_failure(attrib, {}, 801)
        self.assert_get_failure(3, {"spill_mem_bytes": 16}, 801)
        self.assert_get_failure(5, {"ptx_major": 8}, 801)
        self.assert_get_failure(5, {"ptx_minor": 5}, 801)

    def test_unknown_register_count_is_distinct_from_zero(self):
        self.assert_get_failure(policy.ATTR_NUM_REGS, {"num_regs": None}, 801)
        self.assert_get(policy.ATTR_NUM_REGS, {"num_regs": 0}, 0)
        self.assert_get(0, {"num_regs": None, "max_threads_per_block": 0}, 0)

    def test_out_of_range_metadata_is_unsupported(self):
        cases = (
            (0, {"max_threads_per_block": -1}),
            (1, {"static_slm_bytes": -1}),
            (2, {"const_size_bytes": -1}),
            (3, {"private_mem_bytes": -1, "spill_mem_bytes": 8}),
            (3, {"private_mem_bytes": 12, "spill_mem_bytes": -1}),
            (4, {"num_regs": -1}),
            (5, {"ptx_major": 0, "ptx_minor": 1}),
            (5, {"ptx_major": 8, "ptx_minor": 100}),
            (6, {"binary_version": -1}),
            (7, {"cache_mode_ca": 2}),
            (8, {"max_dynamic_smem_bytes": -1}),
            (9, {"preferred_carveout": -1}),
        )
        for attrib, props in cases:
            with self.subTest(attrib=attrib, props=props):
                self.assert_get_failure(attrib, props, 801)

    def test_malformed_properties_raise_value_error(self):
        for props in (None, [], {"num_regs": "47"}, {"ptx_major": 8.0},
                      {"cache_mode_ca": True}, {"static_slm_bytes": None}):
            with self.subTest(props=props), self.assertRaises(ValueError):
                policy.compute_get_value(policy.ATTR_NUM_REGS, props)

    def test_properties_are_unchanged_on_success_and_failure(self):
        props = {"private_mem_bytes": 17, "num_regs": None}
        before = props.copy()
        self.assert_get(3, props, 17)
        self.assert_get(9, props, 0)
        self.assert_get_failure(4, props, 801)
        self.assert_get_failure(-1, props, 1)
        self.assertEqual(props, before)

    def test_null_pointer_precedes_invalid_handle(self):
        for handle_valid in (True, False):
            with self.subTest(handle_valid=handle_valid):
                self.assertEqual(
                    policy.check_func_entry(handle_valid, True, 2, {}),
                    {"return_code": 1, "out_written": False},
                )

    def test_bad_handle_precedes_get_attribute_and_metadata(self):
        for attrib in (999, 4):
            with self.subTest(attrib=attrib):
                self.assertEqual(
                    policy.check_func_entry(False, False, attrib, {"num_regs": "bad"}),
                    {"return_code": 400, "out_written": False},
                )

    def test_pointer_flag_requires_strict_bool_before_handle_check(self):
        for flag in (None, 0, 1, "false"):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                policy.check_func_entry(False, flag, 2, {})

    def test_dynamic_smem_get_tracks_opt_in_and_later_reduction(self):
        attrib = policy.ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES
        props = {"static_slm_bytes": 4096, "max_dynamic_smem_bytes": 16384}
        self.assert_get(attrib, props, 16384)
        for requested in (61440, 8192, 0):
            with self.subTest(requested=requested):
                result = policy.compute_set_value(
                    attrib,
                    requested,
                    static_slm_bytes=props["static_slm_bytes"],
                    hw_slm_bytes=65536,
                )
                self.assertTrue(result["ok"])
                props["max_dynamic_smem_bytes"] = result["applied_value"]
                self.assert_get(attrib, props, requested)

    def test_register_count_transitions_between_integer_zero_and_unknown(self):
        props = {"num_regs": 0}
        attrib = policy.ATTR_NUM_REGS
        self.assert_get(attrib, props, 0)
        self.assertIs(type(policy.compute_get_value(attrib, props)["value"]), int)
        props["num_regs"] = None
        self.assert_get_failure(attrib, props, 801)
        props["num_regs"] = 0
        self.assert_get(attrib, props, 0)
        self.assertIs(type(policy.check_func_entry(True, False, attrib, props)["value"]), int)


class SetAttributeTests(unittest.TestCase):
    def assert_setting(self, attrib, value, allowed, *, static=256, hw=1024):
        limits = {"static_slm_bytes": static, "hw_slm_bytes": hw}
        code = 0 if allowed else 1
        self.assertEqual(
            policy.compute_set_value(attrib, value, **limits),
            {"ok": allowed, "error_code": code, "applied_value": value if allowed else None},
        )
        self.assertEqual(
            policy.check_func_set_entry(True, attrib, value, **limits),
            {"return_code": code, "out_written": allowed},
        )

    def test_unknown_attributes_cannot_be_written(self):
        for attrib in INVALID_ATTRIBUTES:
            with self.subTest(attrib=attrib):
                self.assert_setting(attrib, 1, False)

    def test_every_read_only_attribute_rejects_writes(self):
        for attrib in range(8):
            with self.subTest(attrib=attrib):
                self.assert_setting(attrib, 1, False)

    def test_dynamic_slm_budget_includes_static_allocation(self):
        for value, allowed in ((-1, False), (0, True), (768, True), (769, False)):
            with self.subTest(value=value):
                self.assert_setting(policy.ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES, value, allowed)

    def test_zero_dynamic_slm_still_requires_room_for_static_allocation(self):
        self.assert_setting(8, 0, True, static=0, hw=0)
        self.assert_setting(8, 0, True, static=1024)
        self.assert_setting(8, 0, False, static=1025)

    def test_dynamic_slm_addition_does_not_wrap(self):
        self.assert_setting(8, 1 << 32, False)

    def test_carveout_is_an_inclusive_percentage(self):
        for value, allowed in ((-1, False), (0, True), (50, True), (100, True), (101, False)):
            with self.subTest(value=value):
                self.assert_setting(policy.ATTR_PREFERRED_SHARED_MEMORY_CARVEOUT, value, allowed)

    def test_bad_handle_precedes_set_attribute_and_limits(self):
        for attrib in (-1, 0, 8):
            with self.subTest(attrib=attrib):
                self.assertEqual(
                    policy.check_func_set_entry(
                        False, attrib, -1, static_slm_bytes=-1, hw_slm_bytes=0
                    ),
                    {"return_code": 400, "out_written": False},
                )

    def test_slm_limits_require_non_negative_non_bool_integers(self):
        for bad in (-1, True, False, 1.0, "1", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    policy.compute_set_value(8, 0, static_slm_bytes=bad, hw_slm_bytes=1024)
                with self.assertRaises(ValueError):
                    policy.compute_set_value(8, 0, static_slm_bytes=0, hw_slm_bytes=bad)

    def test_set_value_requires_non_bool_integer(self):
        for attrib in (8, 9):
            for bad in (True, False, 1.0, "1", None):
                with self.subTest(attrib=attrib, bad=bad), self.assertRaises(ValueError):
                    policy.compute_set_value(attrib, bad, static_slm_bytes=0, hw_slm_bytes=1024)

    def test_randomized_set_matches_slm_and_carveout_formulas(self):
        rng = random.Random(801)
        unknown_count = 0
        for _ in range(4096):
            # Sample writable, read-only and unknown attributes on both sides of the enum.
            attrib = rng.choice(
                (8, 9, rng.randrange(8), rng.randint(-999, -1), rng.randint(10, 999))
            )
            hw = rng.randint(0, 131072)
            static = rng.randint(0, 131072)
            remaining = hw - static
            value = rng.choice(
                (-1, 0, 100, 101, rng.randint(1, 99), rng.randint(-1024, 131072),
                 remaining - 1, remaining, remaining + 1)
            )
            allowed = (attrib == 8 and 0 <= value <= remaining) or (
                attrib == 9 and 0 <= value <= 100
            )
            if not 0 <= attrib <= 9:
                unknown_count += 1
            with self.subTest(attrib=attrib, value=value, static=static, hw=hw):
                self.assert_setting(attrib, value, allowed, static=static, hw=hw)
        self.assertGreater(unknown_count, 0)


if __name__ == "__main__":
    unittest.main()
